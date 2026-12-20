"""
Phase 3.2: Automated Utility-Scale PV Site Layout DXF Generator (`ezdxf`) for Ranked Site #1.
Phase 3.2: Automatisierte CAD-Lageplangenerierung (DXF) für den erstplatzierten Standort (#1).

CRITICAL CAD REQUIREMENTS & ENGINEERING DECISIONS:
--------------------------------------------------
1. Exact Required AutoCAD Layers:
   - `MODULE_ROWS`         : South-facing 2P bifacial PV mounting tables quantized to whole strings
                             (28 modules = 14x2P per string), spaced at the Dec 21 winter-solstice
                             shading-free pitch (~10.58 m at 51.5°N).
   - `FENCE`               : Perimeter security & wildlife-permeable fence (2.0 m boundary setback).
   - `ACCESS_ROAD`         : 4.0 m compacted gravel perimeter fire/O&M ring road + 4.5 m central
                             spine road (DIN 14090 fire brigade access).
   - `INVERTERS`           : Decentralized 330 kVA (1,500 V DC / 800 V AC) string inverter blocks
                             placed along the central spine road for direct vehicle serviceability.
   - `TRANSFORMER_STATION` : Walk-in 20 kV medium-voltage transformer & switchgear skid station
                             ("Kompakttrafostation / Übergabestation") positioned near road access.

2. Clean Drawing Area (NO Title Block):
   - Per user specification, NO title block, NO border frame, and NO external legend box are drawn
     in modelspace so the engineer can attach a custom AutoCAD Paper Space layout & title block
     ("Schriftfeld") and plot cleanly to PDF.
   - Coordinates remain in true metric ETRS89 / UTM Zone 32N (EPSG:25832, 1 unit = 1.0 m,
     `$INSUNITS = 6`), with AutoCAD `$EXTMIN/$EXTMAX` and `*Active` viewport pre-zoomed to the site.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import ezdxf
from ezdxf.enums import TextEntityAlignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from shapely.geometry import LineString, MultiPolygon, Polygon, box

from src.cad.solar_geometry import (
    ModuleTableSpec,
    RowSpacingResult,
    WinterSolsticeRowCalculator,
)
from src.config import OUTPUTS_DIR, STUDY_AREA

logger = logging.getLogger(__name__)

REQUIRED_LAYOUT_LAYERS: Tuple[str, ...] = (
    "MODULE_ROWS",
    "FENCE",
    "ACCESS_ROAD",
    "INVERTERS",
    "TRANSFORMER_STATION",
)


@dataclass
class SiteLayoutSummary:
    """Engineering bill-of-quantities produced by the automated CAD layout generator."""

    plot_id: str
    dxf_path: Path
    preview_png_path: Path
    parcel_area_ha: float
    fenced_area_ha: float
    row_spacing: RowSpacingResult
    num_module_tables: int
    num_strings: int
    num_modules: int
    installed_capacity_mwp: float
    num_inverters: int
    inverter_unit_kva: float
    total_ac_capacity_mva: float
    fence_perimeter_m: float


class SiteLayoutDXFGenerator:
    """
    Generates an AutoCAD R2018-compatible `.dxf` site layout for the #1 ranked PV parcel.
    Erzeugt den maßstäblichen AutoCAD-Lageplan (DXF R2018, 1 Einheit = 1 m in EPSG:25832).
    """

    FENCE_SETBACK_M: float = 2.0
    PERIMETER_ROAD_WIDTH_M: float = 4.0
    SPINE_ROAD_WIDTH_M: float = 4.5
    INVERTER_UNIT_KVA: float = 330.0
    TABLE_EXPANSION_GAP_M: float = 0.60

    def __init__(
        self,
        table_spec: ModuleTableSpec = ModuleTableSpec(),
        latitude_deg: float = STUDY_AREA.center_lat,
        outputs_dir: Path = OUTPUTS_DIR,
    ) -> None:
        self.table_spec = table_spec
        self.row_calculator = WinterSolsticeRowCalculator(
            latitude_deg=latitude_deg,
            table_spec=table_spec,
        )
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _clean_polygonal(
        geom: Polygon | MultiPolygon, min_part_area_m2: float = 500.0
    ) -> Polygon | MultiPolygon:
        """Retain all buildable polygon subfields (e.g. U-shaped parcels) while dropping tiny slivers."""
        if isinstance(geom, Polygon):
            return geom if geom.area >= min_part_area_m2 else Polygon()
        if isinstance(geom, MultiPolygon):
            kept = [p for p in geom.geoms if p.area >= min_part_area_m2]
            if not kept:
                return Polygon()
            return kept[0] if len(kept) == 1 else MultiPolygon(kept)
        return Polygon()

    def generate(
        self,
        site_polygon: Polygon,
        plot_id: str = "NDH_PV_381",
        dxf_filename: str = "site_1_layout_nordhausen.dxf",
        preview_filename: str = "phase3_site_1_layout_preview.png",
    ) -> SiteLayoutSummary:
        """
        Build the complete shading-free PV site layout DXF (without title block) and a PNG preview.
        """
        site_poly = self._clean_polygonal(site_polygon, min_part_area_m2=1000.0)
        if site_poly.is_empty:
            raise ValueError("Site #1 polygon is empty; cannot generate CAD layout.")

        # 1. Calculate Dec 21 winter-solstice row spacing at Nordhausen latitude (~51.5°N)
        spacing = self.row_calculator.calculate_row_spacing(south_terrain_slope_pct=0.0)

        # 2. Initialize clean AutoCAD R2018 DXF document with metric units (1 unit = 1 meter)
        doc = ezdxf.new(dxfversion="R2018", setup=True)
        doc.header["$INSUNITS"] = 6       # 6 = Meters
        doc.header["$MEASUREMENT"] = 1    # 1 = Metric
        msp = doc.modelspace()

        self._setup_layers(doc)

        # 3. Construct FENCE (inset 2.0 m inside cadastral parcel boundary)
        fence_poly = self._clean_polygonal(site_poly.buffer(-self.FENCE_SETBACK_M))
        if fence_poly.is_empty:
            raise RuntimeError("Site #1 polygon too narrow after 2.0 m fence setback.")
        self._add_any_geom_to_dxf(msp, fence_poly, layer="FENCE")

        # 4. Construct ACCESS_ROAD (4.0 m perimeter ring road + 4.5 m central N-S spine road)
        # Retaining MultiPolygon subfields ensures U-shaped / pinched agricultural parcels
        # utilize ALL lobes for PV module rows instead of paving secondary lobes as road!
        road_outer = self._clean_polygonal(fence_poly.buffer(-0.8))
        road_inner = self._clean_polygonal(
            road_outer.buffer(-self.PERIMETER_ROAD_WIDTH_M)
        )
        primary_lobe = (
            max(road_inner.geoms, key=lambda p: p.area)
            if isinstance(road_inner, MultiPolygon)
            else road_inner
        )
        min_x, min_y, max_x, max_y = road_outer.bounds
        cx = float(primary_lobe.centroid.x)

        spine_road_poly = box(
            cx - self.SPINE_ROAD_WIDTH_M / 2.0,
            min_y - 2.0,
            cx + self.SPINE_ROAD_WIDTH_M / 2.0,
            max_y + 2.0,
        ).intersection(road_outer)

        # Entrance road connecting perimeter ring road to southern fence gate
        gate_pt_y = float(primary_lobe.bounds[1]) - self.PERIMETER_ROAD_WIDTH_M - 2.0
        entrance_spur = box(
            cx - self.SPINE_ROAD_WIDTH_M / 2.0,
            gate_pt_y,
            cx + self.SPINE_ROAD_WIDTH_M / 2.0,
            float(primary_lobe.bounds[1]) + 2.0,
        ).intersection(fence_poly)

        perimeter_ring = road_outer.difference(road_inner)
        full_road_geom = perimeter_ring.union(spine_road_poly).union(entrance_spur)
        self._add_any_geom_to_dxf(msp, full_road_geom, layer="ACCESS_ROAD")

        # 5. Place TRANSFORMER_STATION (12.0 m x 4.0 m MV skid inside 15.0 m x 7.0 m pad)
        station_skid_poly, station_pad_poly = self._place_transformer_station(
            road_inner=primary_lobe,
            spine_x=cx,
        )
        self._draw_transformer_station_dxf(msp, station_skid_poly, station_pad_poly)

        # 6. Place MODULE_ROWS (strictly inside buildable interior, quantized to whole strings)
        pv_field_zone = (
            road_inner.difference(spine_road_poly.buffer(1.5))
            .difference(station_pad_poly.buffer(2.5))
        )
        table_boxes, total_strings = self._place_module_tables(
            pv_field_zone=pv_field_zone,
            spacing=spacing,
        )
        for tb in table_boxes:
            self._add_polygon_to_dxf(msp, tb, layer="MODULE_ROWS")

        # 7. Place INVERTERS (330 kVA string inverters along central spine road)
        total_modules = total_strings * self.table_spec.modules_per_string
        installed_mwp = round((total_modules * self.table_spec.module_power_wp) / 1_000_000.0, 3)

        # Target DC/AC ratio ~1.10 on 330 kVA inverters
        num_inverters = max(1, int(math.ceil((installed_mwp * 1000.0 / 1.10) / self.INVERTER_UNIT_KVA)))
        inverter_boxes = self._place_inverters(
            num_inverters=num_inverters,
            table_boxes=table_boxes,
            spine_x=cx,
            road_inner=road_inner,
            station_pad=station_pad_poly,
        )
        for inv_box in inverter_boxes:
            self._draw_inverter_block_dxf(msp, inv_box)

        # 8. Configure AutoCAD Extents & Active Viewport (no title block!)
        f_minx, f_miny, f_maxx, f_maxy = fence_poly.bounds
        pad_m = 12.0
        doc.header["$EXTMIN"] = (f_minx - pad_m, f_miny - pad_m, 0.0)
        doc.header["$EXTMAX"] = (f_maxx + pad_m, f_maxy + pad_m, 0.0)
        doc.header["$LIMMIN"] = (f_minx - pad_m, f_miny - pad_m)
        doc.header["$LIMMAX"] = (f_maxx + pad_m, f_maxy + pad_m)

        view_cx = 0.5 * (f_minx + f_maxx)
        view_cy = 0.5 * (f_miny + f_maxy)
        view_h = max(f_maxx - f_minx, f_maxy - f_miny) + 2.0 * pad_m
        for vp in doc.viewports.get_config("*Active"):
            vp.dxf.center = (view_cx, view_cy)
            vp.dxf.height = view_h

        dxf_path = self.outputs_dir / dxf_filename
        doc.saveas(dxf_path)

        # Audit generated DXF immediately to guarantee 0 AutoCAD errors
        auditor = doc.audit()
        if auditor.has_errors:
            raise RuntimeError(f"DXF audit reported errors: {auditor.errors}")

        # 9. Render visual QA PNG preview (separate from clean AutoCAD DXF!)
        preview_path = self.outputs_dir / preview_filename
        self._render_preview_png(
            out_path=preview_path,
            plot_id=plot_id,
            fence_poly=fence_poly,
            road_geom=full_road_geom,
            table_boxes=table_boxes,
            inverter_boxes=inverter_boxes,
            station_skid=station_skid_poly,
            station_pad=station_pad_poly,
            spacing=spacing,
            installed_mwp=installed_mwp,
            num_strings=total_strings,
        )

        fence_perim_m = (
            sum(p.exterior.length for p in fence_poly.geoms)
            if isinstance(fence_poly, MultiPolygon)
            else fence_poly.exterior.length
        )
        summary = SiteLayoutSummary(
            plot_id=plot_id,
            dxf_path=dxf_path,
            preview_png_path=preview_path,
            parcel_area_ha=round(site_poly.area / 10_000.0, 2),
            fenced_area_ha=round(fence_poly.area / 10_000.0, 2),
            row_spacing=spacing,
            num_module_tables=len(table_boxes),
            num_strings=total_strings,
            num_modules=total_modules,
            installed_capacity_mwp=installed_mwp,
            num_inverters=len(inverter_boxes),
            inverter_unit_kva=self.INVERTER_UNIT_KVA,
            total_ac_capacity_mva=round(len(inverter_boxes) * self.INVERTER_UNIT_KVA / 1000.0, 2),
            fence_perimeter_m=round(fence_perim_m, 1),
        )
        logger.info(
            "Generated Site Layout DXF (%s): %d tables, %d strings, %.2f MWp DC, %d inverters, "
            "row pitch %.2f m (Dec 21 sun angle %.2f°).",
            dxf_path.name,
            summary.num_module_tables,
            summary.num_strings,
            summary.installed_capacity_mwp,
            summary.num_inverters,
            spacing.row_pitch_m,
            spacing.solar_elevation_noon_deg,
        )
        return summary

    @staticmethod
    def _setup_layers(doc: ezdxf.document.Drawing) -> None:
        """Create the exact 5 required engineering CAD layers with distinct AutoCAD ACI colors."""
        layer_specs = [
            ("MODULE_ROWS", 5, "CONTINUOUS", 18),          # ACI 5 = Blue
            ("FENCE", 3, "DASHED", 35),                    # ACI 3 = Green (dashed fenceline)
            ("ACCESS_ROAD", 8, "CONTINUOUS", 25),          # ACI 8 = Gravel Grey
            ("INVERTERS", 30, "CONTINUOUS", 30),           # ACI 30 = Orange
            ("TRANSFORMER_STATION", 1, "CONTINUOUS", 50),  # ACI 1 = Red
        ]
        for name, color, ltype, lw in layer_specs:
            if name not in doc.layers:
                doc.layers.add(
                    name=name,
                    color=color,
                    linetype=ltype if ltype in doc.linetypes else "CONTINUOUS",
                    lineweight=lw,
                )

    @staticmethod
    def _add_polygon_to_dxf(msp, poly: Polygon, layer: str) -> None:
        if poly.is_empty:
            return
        ext_pts = [(float(x), float(y)) for x, y in list(poly.exterior.coords)[:-1]]
        if len(ext_pts) >= 3:
            msp.add_lwpolyline(ext_pts, close=True, dxfattribs={"layer": layer})
        for interior in poly.interiors:
            int_pts = [(float(x), float(y)) for x, y in list(interior.coords)[:-1]]
            if len(int_pts) >= 3:
                msp.add_lwpolyline(int_pts, close=True, dxfattribs={"layer": layer})

    def _add_any_geom_to_dxf(self, msp, geom, layer: str) -> None:
        if geom.is_empty:
            return
        if isinstance(geom, Polygon):
            self._add_polygon_to_dxf(msp, geom, layer)
        elif isinstance(geom, MultiPolygon):
            for sub in geom.geoms:
                self._add_polygon_to_dxf(msp, sub, layer)
        elif hasattr(geom, "geoms"):
            for sub in geom.geoms:
                if isinstance(sub, (Polygon, MultiPolygon)):
                    self._add_any_geom_to_dxf(msp, sub, layer)

    def _place_transformer_station(
        self, road_inner: Polygon, spine_x: float
    ) -> Tuple[Polygon, Polygon]:
        """
        Place a 12.0 m x 4.0 m walk-in 20 kV MV Transformer & Switchgear Station inside a
        15.0 m x 7.0 m crane pad right beside the central gravel spine road near the south gate.
        """
        min_x, min_y, max_x, max_y = road_inner.bounds
        pad_w, pad_h = 15.0, 7.0
        skid_w, skid_h = 12.0, 4.0

        # Search along central spine road from south to centroid for first guaranteed interior fit
        for y_offset in range(6, int(max_y - min_y - 12), 4):
            for side in (1.0, -1.0):
                pad_cx = spine_x + side * (self.SPINE_ROAD_WIDTH_M / 2.0 + 1.5 + pad_w / 2.0)
                pad_cy = min_y + y_offset + pad_h / 2.0
                cand_pad = box(
                    pad_cx - pad_w / 2.0,
                    pad_cy - pad_h / 2.0,
                    pad_cx + pad_w / 2.0,
                    pad_cy + pad_h / 2.0,
                )
                if road_inner.contains(cand_pad):
                    skid = box(
                        pad_cx - skid_w / 2.0,
                        pad_cy - skid_h / 2.0,
                        pad_cx + skid_w / 2.0,
                        pad_cy + skid_h / 2.0,
                    )
                    return skid, cand_pad

        # Fallback to road_inner centroid if parcel is highly tapered at south end
        c = road_inner.representative_point()
        skid = box(c.x - 6.0, c.y - 2.0, c.x + 6.0, c.y + 2.0)
        pad = box(c.x - 7.5, c.y - 3.5, c.x + 7.5, c.y + 3.5)
        return skid, pad

    def _draw_transformer_station_dxf(
        self, msp, skid_poly: Polygon, pad_poly: Polygon
    ) -> None:
        """Draw MV station gravel pad, concrete enclosure, and internal Trafo/Switchgear bays."""
        self._add_polygon_to_dxf(msp, pad_poly, layer="TRANSFORMER_STATION")
        self._add_polygon_to_dxf(msp, skid_poly, layer="TRANSFORMER_STATION")

        sx0, sy0, sx1, sy1 = skid_poly.bounds
        # Internal compartment dividers: Trafo Bay 1 | Trafo Bay 2 | 20 kV Switchgear Room
        b1_x = sx0 + (sx1 - sx0) * 0.35
        b2_x = sx0 + (sx1 - sx0) * 0.70
        msp.add_line((b1_x, sy0), (b1_x, sy1), dxfattribs={"layer": "TRANSFORMER_STATION"})
        msp.add_line((b2_x, sy0), (b2_x, sy1), dxfattribs={"layer": "TRANSFORMER_STATION"})
        # Cross-diagonal symbol inside transformer bays
        msp.add_line((sx0, sy0), (b1_x, sy1), dxfattribs={"layer": "TRANSFORMER_STATION"})
        msp.add_line((b1_x, sy0), (b2_x, sy1), dxfattribs={"layer": "TRANSFORMER_STATION"})

    def _place_module_tables(
        self,
        pv_field_zone: Polygon | MultiPolygon,
        spacing: RowSpacingResult,
    ) -> Tuple[List[Polygon], int]:
        """
        Pack East-West oriented, South-facing 2P PV module tables at winter-solstice row pitch,
        quantized strictly to integer 28-module strings (16.16 m single-string or 32.31 m dual-string).
        """
        min_x, min_y, max_x, max_y = pv_field_zone.bounds
        half_depth = spacing.table_horizontal_proj_m / 2.0
        pitch = spacing.row_pitch_m
        one_string_w = self.table_spec.string_length_along_row_m  # ~16.156 m
        two_string_w = 2.0 * one_string_w                         # ~32.312 m

        tables: List[Polygon] = []
        total_strings = 0

        y_center = min_y + half_depth + 1.0
        while y_center + half_depth <= max_y - 0.5:
            y0 = y_center - half_depth
            y1 = y_center + half_depth

            # Sample horizontal chords at south & north edges of the row to find guaranteed safe spans
            line_south = LineString([(min_x - 5.0, y0), (max_x + 5.0, y0)]).intersection(pv_field_zone)
            line_north = LineString([(min_x - 5.0, y1), (max_x + 5.0, y1)]).intersection(pv_field_zone)

            safe_1d = self._horizontal_overlap_intervals(line_south, line_north)
            for seg_x0, seg_x1 in safe_1d:
                cursor_x = seg_x0 + 0.4
                limit_x = seg_x1 - 0.4
                while cursor_x + one_string_w <= limit_x:
                    if cursor_x + two_string_w <= limit_x:
                        tbl_w = two_string_w
                        n_str = 2
                    else:
                        tbl_w = one_string_w
                        n_str = 1

                    cand_tbl = box(cursor_x, y0, cursor_x + tbl_w, y1)
                    if pv_field_zone.contains(cand_tbl):
                        tables.append(cand_tbl)
                        total_strings += n_str
                        cursor_x += tbl_w + self.TABLE_EXPANSION_GAP_M
                    else:
                        cursor_x += 1.0

            y_center += pitch

        return tables, total_strings

    @staticmethod
    def _extract_x_intervals(geom) -> List[Tuple[float, float]]:
        if geom.is_empty:
            return []
        if isinstance(geom, LineString):
            xs = [pt[0] for pt in geom.coords]
            return [(min(xs), max(xs))] if len(xs) >= 2 else []
        intervals: List[Tuple[float, float]] = []
        if hasattr(geom, "geoms"):
            for g in geom.geoms:
                intervals.extend(SiteLayoutDXFGenerator._extract_x_intervals(g))
        return intervals

    def _horizontal_overlap_intervals(
        self, geom_a, geom_b
    ) -> List[Tuple[float, float]]:
        ints_a = self._extract_x_intervals(geom_a)
        ints_b = self._extract_x_intervals(geom_b)
        overlaps: List[Tuple[float, float]] = []
        for a0, a1 in ints_a:
            for b0, b1 in ints_b:
                lo = max(a0, b0)
                hi = min(a1, b1)
                if hi - lo >= self.table_spec.string_length_along_row_m:
                    overlaps.append((lo, hi))
        return sorted(overlaps)

    def _place_inverters(
        self,
        num_inverters: int,
        table_boxes: List[Polygon],
        spine_x: float,
        road_inner: Polygon,
        station_pad: Polygon,
    ) -> List[Polygon]:
        """
        Place decentralized 330 kVA string inverter blocks (1.6 m x 1.0 m) along the edges of
        the central spine road adjacent to PV row ends.
        """
        if not table_boxes:
            return []

        row_ys = sorted({round(0.5 * (tb.bounds[1] + tb.bounds[3]), 2) for tb in table_boxes})
        inv_w, inv_h = 1.2, 0.9
        candidates: List[Polygon] = []

        for ry in row_ys:
            for side in (-1.0, 1.0):
                ix = spine_x + side * (self.SPINE_ROAD_WIDTH_M / 2.0 + 0.15 + inv_w / 2.0)
                cand = box(ix - inv_w / 2.0, ry - inv_h / 2.0, ix + inv_w / 2.0, ry + inv_h / 2.0)
                if (
                    road_inner.contains(cand)
                    and not cand.intersects(station_pad.buffer(1.5))
                    and not any(cand.intersects(tb) for tb in table_boxes)
                ):
                    candidates.append(cand)

        if not candidates:
            return []

        if len(candidates) <= num_inverters:
            return candidates

        # Evenly sample `num_inverters` positions from South to North along the central spine road
        indices = [
            int(round(i * (len(candidates) - 1) / max(num_inverters - 1, 1)))
            for i in range(num_inverters)
        ]
        return [candidates[i] for i in sorted(set(indices))]

    def _draw_inverter_block_dxf(self, msp, inv_poly: Polygon) -> None:
        self._add_polygon_to_dxf(msp, inv_poly, layer="INVERTERS")
        x0, y0, x1, y1 = inv_poly.bounds
        # Diagonal DC/AC converter slash symbol inside inverter footprint
        msp.add_line((x0, y0), (x1, y1), dxfattribs={"layer": "INVERTERS"})

    @staticmethod
    def _render_preview_png(
        out_path: Path,
        plot_id: str,
        fence_poly: Polygon,
        road_geom,
        table_boxes: List[Polygon],
        inverter_boxes: List[Polygon],
        station_skid: Polygon,
        station_pad: Polygon,
        spacing: RowSpacingResult,
        installed_mwp: float,
        num_strings: int,
    ) -> None:
        """Render a high-res visual QA preview PNG of the generated DXF site layout."""
        fig, ax = plt.subplots(figsize=(11, 10.5), dpi=220, facecolor="#0f172a")
        ax.set_facecolor("#1e293b")

        def _fill_geom(geom, fc: str, ec: str, lw: float = 0.8, alpha: float = 0.9, z: int = 2) -> None:
            if geom.is_empty:
                return
            if isinstance(geom, Polygon):
                xs, ys = geom.exterior.xy
                ax.fill(xs, ys, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=z)
                for hole in geom.interiors:
                    hx, hy = hole.xy
                    ax.fill(hx, hy, facecolor="#1e293b", edgecolor=ec, linewidth=lw, zorder=z + 0.1)
            elif hasattr(geom, "geoms"):
                for g in geom.geoms:
                    _fill_geom(g, fc, ec, lw, alpha, z)

        # Roads
        _fill_geom(road_geom, fc="#94a3b8", ec="#cbd5e1", lw=0.6, alpha=0.85, z=2)

        # Fence
        fence_parts = fence_poly.geoms if isinstance(fence_poly, MultiPolygon) else [fence_poly]
        for fp in fence_parts:
            fx, fy = fp.exterior.xy
            ax.plot(fx, fy, color="#22c55e", linestyle="--", linewidth=2.0, zorder=4)

        # Module tables
        for tb in table_boxes:
            tx, ty = tb.exterior.xy
            ax.fill(tx, ty, facecolor="#2563eb", edgecolor="#60a5fa", linewidth=0.45, alpha=0.92, zorder=5)

        # Inverters
        for ib in inverter_boxes:
            ix, iy = ib.exterior.xy
            ax.fill(ix, iy, facecolor="#f97316", edgecolor="#ffedd5", linewidth=0.9, zorder=7)

        # Transformer station
        _fill_geom(station_pad, fc="#64748b", ec="#f87171", lw=1.0, alpha=0.9, z=6)
        _fill_geom(station_skid, fc="#dc2626", ec="#fef2f2", lw=1.3, alpha=0.98, z=8)

        ax.set_aspect("equal")
        ax.set_title(
            f"CAD Site Layout Preview — Site #1 ({plot_id}) | {installed_mwp:.2f} MWp DC "
            f"({len(table_boxes)} Tables, {num_strings} Strings)\n"
            f"Dec 21 Solstice Pitch: {spacing.row_pitch_m:.2f} m (Sun Angle {spacing.solar_elevation_noon_deg:.2f}°, "
            f"Tilt {spacing.tilt_deg:.0f}°, GCR {spacing.ground_coverage_ratio:.2f}) | Note: AutoCAD DXF is Title-Block-Free",
            color="#f8fafc",
            fontsize=10.5,
            fontweight="bold",
            pad=12,
        )
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.set_xlabel("Easting [m, EPSG:25832]", color="#cbd5e1", fontsize=9)
        ax.set_ylabel("Northing [m, EPSG:25832]", color="#cbd5e1", fontsize=9)
        ax.grid(True, linestyle=":", linewidth=0.5, color="#475569", alpha=0.6)

        handles = [
            mpatches.Patch(facecolor="#2563eb", edgecolor="#60a5fa", label="MODULE_ROWS (2P Bifacial Tables)"),
            mpatches.Patch(facecolor="none", edgecolor="#22c55e", linestyle="--", lw=1.8, label="FENCE (2.0 m Setback)"),
            mpatches.Patch(facecolor="#94a3b8", edgecolor="#cbd5e1", label="ACCESS_ROAD (Gravel Ring + Spine)"),
            mpatches.Patch(facecolor="#f97316", edgecolor="#ffedd5", label="INVERTERS (330 kVA String WR)"),
            mpatches.Patch(facecolor="#dc2626", edgecolor="#fef2f2", label="TRANSFORMER_STATION (20 kV Skid)"),
        ]
        ax.legend(handles=handles, loc="upper right", fontsize=8.2, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

"""
Phase 3 Master Facade: Automated CAD Site Layout & Electrical SLD Orchestrator (`ezdxf`).
Zentrale Orchestrierungsklasse für Phase 3 (AutoCAD-Lageplan ohne Schriftfeld & 20-kV-SLD).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd

from src.cad.electrical_sld_dxf import (
    ElectricalSLDDXFGenerator,
    ElectricalSLDSummary,
)
from src.cad.site_layout_dxf import SiteLayoutDXFGenerator, SiteLayoutSummary
from src.config import OUTPUTS_DIR, STUDY_AREA

logger = logging.getLogger(__name__)


@dataclass
class Phase3CADResult:
    """Strongly-typed container for all Phase 3 CAD & Electrical SLD deliverables."""

    site_layout: SiteLayoutSummary
    electrical_sld: ElectricalSLDSummary
    summary_json_path: Path


class CADEngineeringPipeline:
    """
    Executes Phase 3 CAD generation for the #1 ranked PV site from Phase 2:
    1. Winter-solstice shading-free Site Layout DXF (strictly title-block-free for AutoCAD)
    2. 20 kV Electrical Single-Line Diagram (SLD) DXF with voltage-drop cable sizing
    """

    def __init__(
        self,
        latitude_deg: float = STUDY_AREA.center_lat,
        outputs_dir: Path = OUTPUTS_DIR,
    ) -> None:
        self.latitude_deg = latitude_deg
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def run(self, top5_sites: gpd.GeoDataFrame) -> Phase3CADResult:
        if top5_sites.empty:
            raise ValueError("top5_sites GeoDataFrame is empty; cannot run Phase 3 CAD.")

        logger.info("=" * 72)
        logger.info("PHASE 3: Generating Automated AutoCAD DXF Layout & Electrical SLD for Site #1")
        logger.info("=" * 72)

        site1 = top5_sites.sort_values("rank", ascending=True).iloc[0]
        plot_id = str(site1["plot_id"])
        substation_name = str(site1.get("nearest_substation_name", "UW Nordhausen (110/20 kV)"))
        gis_dist_m = float(site1.get("dist_substation_m", 1662.0))

        # 1. Generate Title-Block-Free Site Layout DXF
        layout_gen = SiteLayoutDXFGenerator(
            latitude_deg=self.latitude_deg,
            outputs_dir=self.outputs_dir,
        )
        layout_summary = layout_gen.generate(
            site_polygon=site1.geometry,
            plot_id=plot_id,
        )

        # 2. Generate Electrical Single-Line Diagram (SLD) DXF + 20 kV Cable Sizing
        sld_gen = ElectricalSLDDXFGenerator(outputs_dir=self.outputs_dir)
        sld_summary = sld_gen.generate(
            gis_substation_distance_m=gis_dist_m,
            substation_name=substation_name,
            layout_summary=layout_summary,
        )

        # 3. Export structured JSON engineering manifest for Phase 4 & Phase 5 Streamlit UI
        summary_json_path = self.outputs_dir / "phase3_cad_engineering_summary.json"
        payload = {
            "site_rank": 1,
            "plot_id": plot_id,
            "flik_id": str(site1.get("flik_id", "")),
            "site_layout": {
                **asdict(layout_summary),
                "dxf_path": str(layout_summary.dxf_path.name),
                "preview_png_path": str(layout_summary.preview_png_path.name),
            },
            "electrical_sld": {
                "dxf_path": str(sld_summary.dxf_path.name),
                "preview_png_path": str(sld_summary.preview_png_path.name),
                "substation_name": sld_summary.substation_name,
                "cable_sizing": asdict(sld_summary.cable_sizing),
            },
        }
        summary_json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        logger.info("PHASE 3 COMPLETE: Site Layout DXF & Electrical SLD DXF exported and audited.")
        return Phase3CADResult(
            site_layout=layout_summary,
            electrical_sld=sld_summary,
            summary_json_path=summary_json_path,
        )

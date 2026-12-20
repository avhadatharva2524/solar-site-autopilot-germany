"""
Master Pipeline Orchestrator for 5-10 MWp Ground-Mounted PV Plant Planning in Landkreis Nordhausen.
Zentraler Pipeline-Orchestrator für die automatisierte FF-PV-Projektentwicklung (5-10 MWp)
im Landkreis Nordhausen (Thüringen).

Currently active phases / Aktuell implementierte Phasen:
- [x] Phase 1: Geospatial Data Ingestion & Preprocessing (EPSG:25832)
- [x] Phase 2: GIS Site Screening & MCDA Scoring (Top 5 GeoJSON + Static Map)
- [x] Phase 3: Automated CAD Site Layout & Electrical SLD via ezdxf
- [x] Phase 4: PVGIS/pvlib Yield Simulation & Financial Model Excel Export
- [x] Phase 5: Interactive Streamlit UI (`app/app.py`) & Bilingual Executive Documentation
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_pv_planner")

import geopandas as gpd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cad.cad_pipeline import CADEngineeringPipeline, Phase3CADResult
from src.config import DATA_PROCESSED_DIR
from src.docs_pdf_generator import generate_german_executive_pdf
from src.finance.finance_pipeline import EnergyAndFinancePipeline, Phase4Bundle
from src.gis.data_ingestion import (
    IngestionRecord,
    NordhausenDataPipeline,
    Phase1DataBundle,
)
from src.gis.site_screening import Phase2ScreeningResult, SiteScreeningPipeline


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_cached_phase1_bundle(processed_dir: Path = DATA_PROCESSED_DIR) -> Phase1DataBundle | None:
    """Load already-ingested EPSG:25832 datasets from `data/processed/` when `--use-cached` is passed."""
    dgm_path = processed_dir / "dgm_nordhausen_epsg25832.tif"
    manifest_path = processed_dir / "phase1_ingestion_manifest.json"
    required_vectors = [
        "settlements",
        "forests",
        "water_bodies",
        "field_blocks",
        "protected_areas",
        "substations",
        "power_lines",
        "motorway_a38",
        "railways",
    ]
    if not dgm_path.exists() or not manifest_path.exists():
        return None
    for name in required_vectors:
        if not (processed_dir / f"{name}_epsg25832.geojson").exists():
            return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = [IngestionRecord(**rec) for rec in manifest.get("layers", [])]
    loaded = {
        name: gpd.read_file(processed_dir / f"{name}_epsg25832.geojson")
        for name in required_vectors
    }
    return Phase1DataBundle(
        dgm_path=dgm_path,
        settlements=loaded["settlements"],
        forests=loaded["forests"],
        water_bodies=loaded["water_bodies"],
        field_blocks=loaded["field_blocks"],
        protected_areas=loaded["protected_areas"],
        substations=loaded["substations"],
        power_lines=loaded["power_lines"],
        motorway_a38=loaded["motorway_a38"],
        railways=loaded["railways"],
        records=records,
    )


def print_phase1_summary(bundle: Phase1DataBundle) -> None:
    print("\n" + "=" * 95)
    print("PHASE 1 AUDIT SUMMARY - LANDKREIS NORDHAUSEN GEODATA PIPELINE (CRS: EPSG:25832)")
    print("=" * 95)
    print(f"{'Layer Name':<18} | {'Source Tier':<22} | {'CRS':<10} | {'Volume':<22} | {'Time'}")
    print("-" * 95)
    for rec in bundle.records:
        print(
            f"{rec.layer_name:<18} | {rec.source_tier:<22} | {rec.crs:<10} | "
            f"{rec.feature_or_pixel_count:<22} | {rec.elapsed_seconds:.2f}s"
        )
    print("=" * 95)


def print_phase2_summary(res: Phase2ScreeningResult) -> None:
    print("\n" + "=" * 110)
    print("PHASE 2 TOP 5 PV SITES - LANDKREIS NORDHAUSEN MCDA RANKING (CRS: EPSG:25832)")
    print("=" * 110)
    print(
        f"{'Rank':<5} | {'Plot ID':<11} | {'Area (ha)':<10} | {'MWp':<8} | "
        f"{'Slope':<7} | {'Aspect':<10} | {'Dist UW':<9} | {'Dist A38/Rail':<13} | {'Score'}"
    )
    print("-" * 110)
    for _, r in res.top5_sites.iterrows():
        asp = float(r["mean_aspect_deg"])
        asp_str = "Flat" if asp < 0 else f"{asp:.1f} deg"
        print(
            f"#{int(r['rank']):<4} | {str(r['plot_id']):<11} | {float(r['net_area_ha']):>6.2f} ha | "
            f"{float(r['planned_capacity_mwp']):>4.2f} MWp | {float(r['mean_slope_pct']):>5.1f}% | "
            f"{asp_str:<10} | {float(r['dist_substation_m'])/1000:>6.2f} km | "
            f"{float(r['dist_transport_min_m'])/1000:>10.2f} km | {float(r['composite_score']):>6.2f}/100"
        )
    print("-" * 110)
    print(f"Top 5 GeoJSON : {res.top5_geojson_path}")
    print(f"Summary CSV   : {res.summary_csv_path}")
    print(f"Screening Map : {res.map_image_path}")
    print("=" * 110)


def print_phase3_summary(res: Phase3CADResult) -> None:
    lay = res.site_layout
    sp = lay.row_spacing
    sld = res.electrical_sld
    cb = sld.cable_sizing

    print("\n" + "=" * 110)
    print(f"PHASE 3 CAD & ELECTRICAL ENGINEERING SUMMARY — SITE #1 ({lay.plot_id})")
    print("=" * 110)
    print(
        f"Winter Solstice Pitch (Dec 21 @ {sp.latitude_deg:.2f}°N) : "
        f"Sun Angle = {sp.solar_elevation_noon_deg:.2f}° | Tilt = {sp.tilt_deg:.0f}° | "
        f"Pitch = {sp.row_pitch_m:.2f} m | GCR = {sp.ground_coverage_ratio:.2f}"
    )
    print(
        f"Physical Site Layout ({lay.parcel_area_ha:.2f} ha)             : "
        f"{lay.num_module_tables} Tables | {lay.num_strings} Strings ({lay.num_modules:,} Modules) | "
        f"{lay.installed_capacity_mwp:.2f} MWp DC | {lay.num_inverters}x {lay.inverter_unit_kva:.0f} kVA Inverters"
    )
    print(
        f"20 kV MV Cable ({cb.design_capacity_mwp:.1f} MWp -> {sld.substation_name[:18]}) : "
        f"{cb.cable_designation} | L = {cb.routed_cable_length_m:.0f} m | "
        f"I_max = {cb.max_current_a:.1f} A (I_z = {cb.rated_ampacity_total_a:.0f} A) | "
        f"dU = {cb.voltage_drop_v:.1f} V ({cb.voltage_drop_pct:.2f}%)"
    )
    print("-" * 110)
    print(f"Site Layout DXF (No Title Block) : {lay.dxf_path}")
    print(f"Electrical SLD DXF               : {sld.dxf_path}")
    print("=" * 110)


def print_phase4_summary(res: Phase4Bundle) -> None:
    yr = res.yield_result
    sm = yr.south_metrics
    ew = yr.east_west_metrics

    print("\n" + "=" * 118)
    print(
        f"PHASE 4 YIELD SIMULATION & 2026 FINANCIAL MODEL SUMMARY "
        f"(TMY Source: {yr.weather_source}, GHI = {yr.annual_ghi_kwh_m2:.1f} kWh/m²/yr)"
    )
    print("=" * 118)
    print(
        f"  [South Optimal 32°]   Specific Yield: {sm.specific_yield_kwh_per_kwp:>6.1f} kWh/kWp | "
        f"Annual AC: {sm.annual_ac_energy_mwh:>8.1f} MWh | PR: {sm.performance_ratio_pct:>5.2f}% | "
        f"Shoulder (<10h/>15h): {sm.morning_evening_share_pct:.1f}%"
    )
    print(
        f"  [East-West Dome 12°]  Specific Yield: {ew.specific_yield_kwh_per_kwp:>6.1f} kWh/kWp | "
        f"Annual AC: {ew.annual_ac_energy_mwh:>8.1f} MWh | PR: {ew.performance_ratio_pct:>5.2f}% | "
        f"Shoulder (<10h/>15h): {ew.morning_evening_share_pct:.1f}%"
    )
    print("-" * 118)
    print(
        f"{'Financial Scenario':<38} | {'CAPEX (EUR)':<13} | {'OPEX Yr1':<11} | "
        f"{'LCOE':<14} | {'WACC':<6} | {'NPV (EUR)':<13} | {'IRR':<7} | {'Payback'}"
    )
    print("-" * 118)
    for sc in res.scenarios:
        print(
            f"{sc.scenario_name:<38} | {sc.total_capex_eur:>11,.0f} € | {sc.year1_opex_eur:>9,.0f} € | "
            f"{sc.lcoe_eur_per_mwh:>6.2f} EUR/MWh | {sc.wacc_pct:>4.2f}% | "
            f"{sc.npv_eur:>11,.0f} € | {sc.irr_pct:>5.2f}% | {sc.simple_payback_years:>4.1f} yrs"
        )
    print("-" * 118)
    print(f"Monthly Yield CSV   : {yr.monthly_csv_path}")
    print(f"Summary Yield CSV   : {yr.summary_csv_path}")
    print(f"Financial Excel     : {res.excel_path}")
    print("=" * 118 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Automated 5-10 MWp PV Development Pipeline - Landkreis Nordhausen"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip external WFS/WCS/Overpass/PVGIS calls and use deterministic Nordhausen fallbacks.",
    )
    parser.add_argument(
        "--use-cached",
        action="store_true",
        help="Reuse cached Phase 1 EPSG:25832 layers and cached PVGIS TMY dataset if present.",
    )
    args = parser.parse_args()

    configure_logging()

    bundle = load_cached_phase1_bundle() if args.use_cached else None
    if bundle is None:
        phase1_pipeline = NordhausenDataPipeline(offline_mode=args.offline)
        bundle = phase1_pipeline.run()
    print_phase1_summary(bundle)

    phase2_pipeline = SiteScreeningPipeline()
    phase2_result = phase2_pipeline.run(bundle=bundle, render_map=True)
    print_phase2_summary(phase2_result)

    phase3_pipeline = CADEngineeringPipeline()
    phase3_result = phase3_pipeline.run(top5_sites=phase2_result.top5_sites)
    print_phase3_summary(phase3_result)

    phase4_pipeline = EnergyAndFinancePipeline(offline_mode=args.offline)
    phase4_result = phase4_pipeline.run(use_cached_tmy=args.use_cached)
    print_phase4_summary(phase4_result)

    pdf_path = generate_german_executive_pdf()
    print(f"Phase 5 German IC Executive PDF : {pdf_path}")
    print("Launch Streamlit Dashboard      : streamlit run app/app.py\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

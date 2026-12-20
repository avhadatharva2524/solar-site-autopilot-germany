"""
Phase 3 Automated Verification Suite: Winter Solstice Row Pitch, Title-Block-Free Site Layout DXF,
20 kV Medium-Voltage Cable Voltage-Drop Sizing, and Electrical SLD DXF Audit.
"""

from __future__ import annotations

from pathlib import Path

import ezdxf
import pytest
from shapely.geometry import box

from src.cad.electrical_sld_dxf import ElectricalSLDDXFGenerator, MVCableSizer
from src.cad.site_layout_dxf import REQUIRED_LAYOUT_LAYERS, SiteLayoutDXFGenerator
from src.cad.solar_geometry import ModuleTableSpec, WinterSolsticeRowCalculator


def test_winter_solstice_row_spacing_nordhausen() -> None:
    """
    Verify Dec 21 solar noon elevation (~15.06° at 51.5°N) and shading-free row pitch math.
    """
    calc = WinterSolsticeRowCalculator(latitude_deg=51.50, table_spec=ModuleTableSpec(tilt_deg=20.0))
    res = calc.calculate_row_spacing()

    assert res.solar_elevation_noon_deg == pytest.approx(15.06, abs=0.05)
    # 2P table slant ~ 4.784 m -> horiz ~ 4.495 m, delta_h ~ 1.636 m, shadow ~ 6.08 m, pitch ~ 10.58 m
    assert 10.2 <= res.row_pitch_m <= 11.0
    assert 0.42 <= res.ground_coverage_ratio <= 0.48


def test_site_layout_dxf_layers_audit_and_no_title_block(tmp_path: Path) -> None:
    """
    Verify SiteLayoutDXFGenerator creates all 5 mandatory layers, populates each with geometry,
    passes ezdxf audit with 0 errors, and contains ZERO title-block TEXT/MTEXT entities.
    """
    # Representative ~8.1 ha parcel in EPSG:25832 (300m x 270m)
    parcel = box(624_500.0, 5_703_000.0, 624_800.0, 5_703_270.0)
    gen = SiteLayoutDXFGenerator(latitude_deg=51.505, outputs_dir=tmp_path)
    summary = gen.generate(site_polygon=parcel, plot_id="TEST_SITE_1")

    assert summary.dxf_path.exists()
    assert summary.preview_png_path.exists()
    assert 5.0 <= summary.installed_capacity_mwp <= 8.5

    doc = ezdxf.readfile(summary.dxf_path)
    auditor = doc.audit()
    assert not auditor.has_errors

    # Check all 5 required layers exist and contain entities
    msp = doc.modelspace()
    layer_names = {layer.dxf.name for layer in doc.layers}
    for req_layer in REQUIRED_LAYOUT_LAYERS:
        assert req_layer in layer_names
        entities_on_layer = [e for e in msp if e.dxf.layer == req_layer]
        assert len(entities_on_layer) > 0, f"Expected entities on layer {req_layer}"

    # CRITICAL CONSTRAINT: Drawing area must be clean (NO title block / text entities in modelspace)
    text_entities = [e for e in msp if e.dxftype() in ("TEXT", "MTEXT")]
    assert len(text_entities) == 0


def test_mv_cable_sizing_and_electrical_sld_dxf(tmp_path: Path) -> None:
    """
    Verify 10 MWp @ 20 kV medium-voltage cable sizing formulas and SLD DXF generation & audit.
    """
    sizer = MVCableSizer(
        design_capacity_mwp=10.0,
        nominal_voltage_kv=20.0,
        cos_phi=0.95,
        route_tortuosity_factor=1.20,
        max_allowed_vdrop_pct=1.00,
    )
    res = sizer.size_cable(gis_distance_m=1662.1)

    # I_max = 10,000,000 / (sqrt(3) * 20,000 * 0.95) = 303.87 A -> selects 240 mm² Al (Iz = 360 A)
    assert res.max_current_a == pytest.approx(303.87, abs=0.2)
    assert res.selected_cross_section_mm2 == 240
    assert res.rated_ampacity_total_a >= res.max_current_a
    assert 0.5 < res.voltage_drop_pct <= 1.0

    sld_gen = ElectricalSLDDXFGenerator(cable_sizer=sizer, outputs_dir=tmp_path)
    sld_summary = sld_gen.generate(
        gis_substation_distance_m=1662.1,
        substation_name="UW Nordhausen",
    )

    assert sld_summary.dxf_path.exists()
    assert sld_summary.preview_png_path.exists()

    doc = ezdxf.readfile(sld_summary.dxf_path)
    assert not doc.audit().has_errors

    all_texts = " | ".join(
        e.dxf.text for e in doc.modelspace() if e.dxftype() == "TEXT"
    )
    for keyword in ("PV STRINGS", "INVERTERS", "MV TRANSFORMER", "240 mm", "GRID SUBSTATION"):
        assert keyword in all_texts

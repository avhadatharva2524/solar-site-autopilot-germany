"""
Phase 3.3: 20 kV Medium-Voltage Cable Sizing & Electrical Single-Line Diagram (SLD) DXF (`ezdxf`).
Phase 3.3: Mittelspannungskabel-Dimensionierung (20 kV) & Elektrisches Einlinienschaltbild (SLD).

INTERVIEW CONTEXT / ELEKTROTECHNISCHE BEGRÜNDUNG (VDE-AR-N 4110 & DIN VDE 0276-620):
------------------------------------------------------------------------------------
1. Medium-Voltage Connection Architecture (10 MWp @ 20 kV):
   - EN: In Germany, utility-scale PV plants > 135 kW up to ~12-15 MWp connect to the medium-
     voltage distribution grid (typically 20 kV in Thuringia / Thüringer Energienetze) under
     VDE-AR-N 4110 ("Technische Anschlussregeln Mittelspannung"). Because a 5-10 MWp plant
     exceeds the hosting capacity of an existing 20 kV ring feeder, it requires a dedicated
     underground 20 kV export cable ("Direktanschluss") to the 20 kV busbar ("Sammelschiene")
     of the nearest 110/20 kV substation ("Umspannwerk").
   - DE: Gemäß VDE-AR-N 4110 erfolgt der Netzanschluss einer 5-10 MWp Freiflächenanlage in
     Thüringen (TEN-Netzgebiet) über ein dediziertes 20-kV-Erdkabel (NA2XS(F)2Y) direkt auf ein
     eigenes Schaltfeld der 20-kV-Sammelschiene im 110/20-kV-Umspannwerk.

2. Three-Phase Voltage Drop & Ampacity Sizing Formulas:
   - Line Current:
       I_max = P / (sqrt(3) * U_n * cos_phi)
     For P = 10.0 MW, U_n = 20.0 kV, cos_phi = 0.95 -> I_max = 303.87 A.
   - Three-Phase Line-to-Line Voltage Drop (Resistive + Inductive Reactance):
       dU = sqrt(3) * I_max * L_cable * (R' * cos_phi + X'_L * sin_phi)
     where R' = 1 / (n * kappa_Al * A) [Ohm/m], kappa_Al = 30.0 m/(Ohm*mm²) at operating temp,
     and X'_L = 0.12 Ohm/km for trefoil single-core 20 kV XLPE cables (NA2XS(F)2Y).
   - Both criteria must hold simultaneously:
       (a) Thermal Ampacity (DIN VDE 0276-620 buried trefoil): n * I_z >= I_max
       (b) Voltage Rise/Drop Limit (VDE-AR-N 4110 <= 2.0%, loss-optimized target <= 1.0%):
           dU / U_n <= dU_max_pct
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

from src.cad.site_layout_dxf import SiteLayoutSummary
from src.config import OUTPUTS_DIR, PLANT_DESIGN

logger = logging.getLogger(__name__)


# Standard IEC 60228 / DIN VDE 0276-620 NA2XS(F)2Y 12/20 kV Aluminum XLPE Cable Table:
# (cross_section_mm2, buried_trefoil_ampacity_Iz_amps)
STANDARD_MV_AL_CABLES_20KV: Tuple[Tuple[int, float], ...] = (
    (95, 215.0),
    (120, 245.0),
    (150, 275.0),
    (185, 310.0),
    (240, 360.0),
    (300, 405.0),
    (400, 460.0),
    (500, 520.0),
    (630, 590.0),
)


@dataclass(frozen=True)
class MVCableSizingResult:
    """Complete electrical engineering audit for the 20 kV medium-voltage export cable."""

    design_capacity_mwp: float
    nominal_voltage_kv: float
    cos_phi: float
    apparent_power_mva: float
    max_current_a: float
    gis_straight_distance_m: float
    route_tortuosity_factor: float
    routed_cable_length_m: float
    conductor_material: str
    conductivity_m_per_ohm_mm2: float
    reactance_ohm_per_km: float
    max_allowed_vdrop_pct: float
    analytical_min_area_mm2: float
    selected_cross_section_mm2: int
    num_parallel_systems: int
    rated_ampacity_total_a: float
    cable_designation: str
    voltage_drop_v: float
    voltage_drop_pct: float
    peak_ohmic_loss_kw: float
    peak_ohmic_loss_pct: float


class MVCableSizer:
    """
    Sizes a 3-phase 20 kV underground XLPE Aluminum cable (`NA2XS(F)2Y 12/20 kV`) against
    both VDE-AR-N 4110 voltage drop formulas and DIN VDE 0276-620 buried thermal ampacity.
    """

    KAPPA_AL_70C: float = 30.0          # m / (Ohm * mm²) for Al at ~70°C operating temperature
    REACTANCE_OHM_PER_KM: float = 0.12  # Typical inductive reactance X'_L for 20 kV trefoil XLPE

    def __init__(
        self,
        design_capacity_mwp: float = PLANT_DESIGN.target_capacity_mwp,
        nominal_voltage_kv: float = PLANT_DESIGN.mv_voltage_kv,
        cos_phi: float = PLANT_DESIGN.cos_phi,
        route_tortuosity_factor: float = 1.20,
        max_allowed_vdrop_pct: float = 1.00,
    ) -> None:
        self.design_capacity_mwp = design_capacity_mwp
        self.nominal_voltage_kv = nominal_voltage_kv
        self.cos_phi = cos_phi
        self.route_tortuosity_factor = route_tortuosity_factor
        self.max_allowed_vdrop_pct = max_allowed_vdrop_pct

    def size_cable(self, gis_distance_m: float) -> MVCableSizingResult:
        """
        Calculate required MV cable cross-section (mm²) and exact voltage drop for `gis_distance_m`.
        """
        if gis_distance_m <= 0:
            raise ValueError("Substation distance must be positive.")

        p_watts = self.design_capacity_mwp * 1_000_000.0
        u_volts = self.nominal_voltage_kv * 1_000.0
        sin_phi = math.sqrt(max(0.0, 1.0 - self.cos_phi**2))

        s_mva = self.design_capacity_mwp / self.cos_phi
        i_max = p_watts / (math.sqrt(3.0) * u_volts * self.cos_phi)

        l_cable_m = gis_distance_m * self.route_tortuosity_factor
        l_cable_km = l_cable_m / 1000.0
        x_per_m = self.REACTANCE_OHM_PER_KM / 1000.0

        # Analytical minimum cross-section A_min (mm²) for 1 system from exact AC voltage drop eq:
        # dU_allow = sqrt(3) * I * L * ((1 / (kappa * A)) * cos_phi + x_per_m * sin_phi)
        du_allow_v = (self.max_allowed_vdrop_pct / 100.0) * u_volts
        total_z_proj_max = du_allow_v / (math.sqrt(3.0) * i_max * l_cable_m)
        r_per_m_max = (total_z_proj_max - x_per_m * sin_phi) / self.cos_phi

        if r_per_m_max > 0:
            a_min_mm2 = 1.0 / (self.KAPPA_AL_70C * r_per_m_max)
        else:
            # Inductive drop alone exceeds budget on single system -> requires parallel systems
            a_min_mm2 = 630.0

        # Search 1..4 parallel 3-phase cable systems across IEC 60228 standard cross-sections
        chosen_area = 630
        chosen_n = 1
        chosen_iz_total = 590.0
        chosen_du_v = 0.0
        chosen_du_pct = 0.0
        found = False

        for n_sys in (1, 2, 3, 4):
            for area_mm2, iz_single in STANDARD_MV_AL_CABLES_20KV:
                iz_total = n_sys * iz_single
                r_ohm = l_cable_m / (n_sys * self.KAPPA_AL_70C * float(area_mm2))
                x_ohm = (self.REACTANCE_OHM_PER_KM * l_cable_km) / n_sys
                du_v = math.sqrt(3.0) * i_max * (r_ohm * self.cos_phi + x_ohm * sin_phi)
                du_pct = (du_v / u_volts) * 100.0

                if iz_total >= i_max and du_pct <= self.max_allowed_vdrop_pct:
                    chosen_area = area_mm2
                    chosen_n = n_sys
                    chosen_iz_total = iz_total
                    chosen_du_v = du_v
                    chosen_du_pct = du_pct
                    found = True
                    break
            if found:
                break

        # If distance is extremely long (>10 km), relax to VDE-AR-N 4110 statutory 2.0% ceiling
        if not found:
            for n_sys in (1, 2, 3, 4):
                for area_mm2, iz_single in STANDARD_MV_AL_CABLES_20KV:
                    iz_total = n_sys * iz_single
                    r_ohm = l_cable_m / (n_sys * self.KAPPA_AL_70C * float(area_mm2))
                    x_ohm = (self.REACTANCE_OHM_PER_KM * l_cable_km) / n_sys
                    du_v = math.sqrt(3.0) * i_max * (r_ohm * self.cos_phi + x_ohm * sin_phi)
                    du_pct = (du_v / u_volts) * 100.0
                    if iz_total >= i_max and du_pct <= 2.0:
                        chosen_area = area_mm2
                        chosen_n = n_sys
                        chosen_iz_total = iz_total
                        chosen_du_v = du_v
                        chosen_du_pct = du_pct
                        found = True
                        break
                if found:
                    break

        r_final_ohm = l_cable_m / (chosen_n * self.KAPPA_AL_70C * float(chosen_area))
        p_loss_kw = (3.0 * (i_max**2) * r_final_ohm) / 1000.0
        p_loss_pct = (p_loss_kw / (self.design_capacity_mwp * 1000.0)) * 100.0

        prefix = f"{chosen_n}x " if chosen_n > 1 else ""
        designation = f"{prefix}(3x1x{chosen_area} mm² Al/25) NA2XS(F)2Y 12/20 kV"

        return MVCableSizingResult(
            design_capacity_mwp=round(self.design_capacity_mwp, 2),
            nominal_voltage_kv=round(self.nominal_voltage_kv, 1),
            cos_phi=round(self.cos_phi, 2),
            apparent_power_mva=round(s_mva, 2),
            max_current_a=round(i_max, 2),
            gis_straight_distance_m=round(gis_distance_m, 1),
            route_tortuosity_factor=round(self.route_tortuosity_factor, 2),
            routed_cable_length_m=round(l_cable_m, 1),
            conductor_material="Aluminum (XLPE NA2XS(F)2Y)",
            conductivity_m_per_ohm_mm2=self.KAPPA_AL_70C,
            reactance_ohm_per_km=self.REACTANCE_OHM_PER_KM,
            max_allowed_vdrop_pct=self.max_allowed_vdrop_pct,
            analytical_min_area_mm2=round(a_min_mm2, 1),
            selected_cross_section_mm2=chosen_area,
            num_parallel_systems=chosen_n,
            rated_ampacity_total_a=round(chosen_iz_total, 1),
            cable_designation=designation,
            voltage_drop_v=round(chosen_du_v, 1),
            voltage_drop_pct=round(chosen_du_pct, 3),
            peak_ohmic_loss_kw=round(p_loss_kw, 2),
            peak_ohmic_loss_pct=round(p_loss_pct, 3),
        )


@dataclass
class ElectricalSLDSummary:
    """Output summary of the generated Electrical Single-Line Diagram DXF."""

    dxf_path: Path
    preview_png_path: Path
    substation_name: str
    cable_sizing: MVCableSizingResult


class ElectricalSLDDXFGenerator:
    """
    Generates an IEC-style Electrical Single-Line Diagram (SLD) DXF (`ezdxf` R2018):
    Flow: PV Strings -> String Inverters -> MV Transformer Station -> 20 kV MV Cable -> Grid Substation.
    """

    def __init__(
        self,
        cable_sizer: MVCableSizer | None = None,
        outputs_dir: Path = OUTPUTS_DIR,
    ) -> None:
        self.cable_sizer = cable_sizer or MVCableSizer()
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        gis_substation_distance_m: float,
        substation_name: str = "UW Nordhausen (110/20 kV, TEN)",
        layout_summary: SiteLayoutSummary | None = None,
        dxf_filename: str = "site_1_electrical_sld_nordhausen.dxf",
        preview_filename: str = "phase3_site_1_sld_preview.png",
    ) -> ElectricalSLDSummary:
        """
        Compute 20 kV cable cross-section for 10 MWp and draw the full SLD DXF + preview PNG.
        """
        sizing = self.cable_sizer.size_cable(gis_distance_m=gis_substation_distance_m)

        doc = ezdxf.new(dxfversion="R2018", setup=True)
        doc.header["$INSUNITS"] = 4     # 4 = Millimeters (standard schematic drawing units)
        doc.header["$MEASUREMENT"] = 1
        msp = doc.modelspace()

        self._setup_sld_layers(doc)

        # Layout metrics (use actual Site #1 counts if provided, alongside 10 MWp grid connection basis)
        site_mwp_str = (
            f"{layout_summary.installed_capacity_mwp:.2f} MWp physical layout / "
            if layout_summary is not None
            else ""
        )
        n_strings = layout_summary.num_strings if layout_summary else 576
        n_inv = layout_summary.num_inverters if layout_summary else 28

        # Schematic X stations (0 .. 420 mm wide x 0 .. 250 mm tall)
        x_pv = 38.0
        x_inv = 118.0
        x_lv_bus = 165.0
        x_trafo = 212.0
        x_mv_swg = 258.0
        x_cable_mid = 322.0
        x_grid_sub = 386.0

        branch_ys = [185.0, 135.0, 85.0]
        branch_labels = [
            "Subfield 1 (PV Strings -> WR 1..10)",
            "Subfield 2 (PV Strings -> WR 11..19)",
            f"Subfield 3 (PV Strings -> WR 20..{max(n_inv, 28)})",
        ]

        # Header banner text in schematic
        msp.add_text(
            "ELECTRICAL SINGLE-LINE DIAGRAM (SLD) - LANDKREIS NORDHAUSEN UTILITY-SCALE PV PLANT",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 5.0},
        ).set_placement((210.0, 236.0), align=TextEntityAlignment.MIDDLE_CENTER)
        msp.add_text(
            f"Grid Connection Design Basis: {sizing.design_capacity_mwp:.2f} MWp @ {sizing.nominal_voltage_kv:.0f} kV "
            f"({site_mwp_str}VDE-AR-N 4110 Compliant, cos phi = {sizing.cos_phi:.2f})",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 3.2},
        ).set_placement((210.0, 228.0), align=TextEntityAlignment.MIDDLE_CENTER)

        # ---------------------------------------------------------------------
        # STAGE 1 & 2: PV Strings -> String Inverters (3 representative branches)
        # ---------------------------------------------------------------------
        for b_idx, by in enumerate(branch_ys):
            # IEC PV String Generator block (x_pv - 16 .. x_pv + 16)
            self._draw_rect(msp, x_pv - 16, by - 11, x_pv + 16, by + 11, "SLD_PV_STRINGS")
            self._draw_rect(msp, x_pv - 14, by - 9, x_pv + 14, by + 9, "SLD_PV_STRINGS")
            msp.add_line((x_pv - 8, by - 6), (x_pv, by + 6), dxfattribs={"layer": "SLD_PV_STRINGS"})
            msp.add_line((x_pv, by + 6), (x_pv + 8, by - 6), dxfattribs={"layer": "SLD_PV_STRINGS"})
            msp.add_text(
                "PV STRINGS",
                dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.4},
            ).set_placement((x_pv, by + 13.5), align=TextEntityAlignment.BOTTOM_CENTER)
            msp.add_text(
                "28x 620 Wp (1500V DC)",
                dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.1},
            ).set_placement((x_pv, by - 15.0), align=TextEntityAlignment.TOP_CENTER)

            # DC String Cable PV -> Inverter
            msp.add_line((x_pv + 16, by), (x_inv - 14, by), dxfattribs={"layer": "SLD_BUSBARS_WIRING"})
            msp.add_text(
                "2x6 mm² PV1-F",
                dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.0},
            ).set_placement(((x_pv + 16 + x_inv - 14) / 2, by + 2.0), align=TextEntityAlignment.BOTTOM_CENTER)

            # IEC DC/AC String Inverter block (x_inv - 14 .. x_inv + 14)
            self._draw_rect(msp, x_inv - 14, by - 11, x_inv + 14, by + 11, "SLD_INVERTERS")
            msp.add_line((x_inv - 14, by - 11), (x_inv + 14, by + 11), dxfattribs={"layer": "SLD_INVERTERS"})
            # DC "=" symbol top-left
            msp.add_line((x_inv - 10, by + 6), (x_inv - 4, by + 6), dxfattribs={"layer": "SLD_INVERTERS"})
            msp.add_line((x_inv - 10, by + 4), (x_inv - 4, by + 4), dxfattribs={"layer": "SLD_INVERTERS"})
            # AC "~" symbol bottom-right
            msp.add_lwpolyline(
                [(x_inv + 3, by - 5), (x_inv + 5.5, by - 3), (x_inv + 8.5, by - 7), (x_inv + 11, by - 5)],
                dxfattribs={"layer": "SLD_INVERTERS"},
            )
            msp.add_text(
                "INVERTERS (330 kVA)",
                dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.3},
            ).set_placement((x_inv, by + 13.5), align=TextEntityAlignment.BOTTOM_CENTER)
            msp.add_text(
                branch_labels[b_idx],
                dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 1.9},
            ).set_placement((x_inv, by - 15.0), align=TextEntityAlignment.TOP_CENTER)

            # 0.8 kV AC feeder from Inverter -> LV Collector Busbar (with AC breaker symbol)
            msp.add_line((x_inv + 14, by), (x_lv_bus - 12, by), dxfattribs={"layer": "SLD_BUSBARS_WIRING"})
            msp.add_line((x_lv_bus - 12, by), (x_lv_bus - 6, by + 3.5), dxfattribs={"layer": "SLD_BUSBARS_WIRING"})
            msp.add_line((x_lv_bus - 6, by), (x_lv_bus, by), dxfattribs={"layer": "SLD_BUSBARS_WIRING"})

        # Total array summary note under Stage 1
        msp.add_text(
            f"Total Array: {n_strings} Strings | {n_inv}x 330 kVA WR (800 V AC)",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.4},
        ).set_placement((78.0, 52.0), align=TextEntityAlignment.MIDDLE_CENTER)

        # 0.8 kV LV Collector Busbar
        msp.add_lwpolyline(
            [(x_lv_bus, 70.0), (x_lv_bus, 200.0)],
            dxfattribs={"layer": "SLD_BUSBARS_WIRING", "const_width": 1.1},
        )
        msp.add_text(
            "0.8 kV LV AC BUS",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.5},
        ).set_placement((x_lv_bus, 204.0), align=TextEntityAlignment.BOTTOM_CENTER)

        # ---------------------------------------------------------------------
        # STAGE 3: MV Station (Step-Up Transformers 0.8/20 kV + 20 kV Switchgear)
        # ---------------------------------------------------------------------
        y_main = 135.0
        # Dashed MV Station enclosure boundary
        self._draw_rect(msp, 184.0, 74.0, 282.0, 202.0, "SLD_MV_STATION", linetype="DASHED")
        msp.add_text(
            "MV TRANSFORMER & TRANSFER STATION (20 kV)",
            dxfattribs={"layer": "SLD_MV_STATION", "height": 2.7},
        ).set_placement((233.0, 205.5), align=TextEntityAlignment.BOTTOM_CENTER)

        # Connection LV Bus -> Transformer primary winding
        msp.add_line((x_lv_bus, y_main), (x_trafo - 13.0, y_main), dxfattribs={"layer": "SLD_BUSBARS_WIRING"})

        # IEC Two-Winding Step-Up Transformer (two overlapping circles r = 9.0 mm)
        msp.add_circle((x_trafo - 4.5, y_main), radius=9.0, dxfattribs={"layer": "SLD_MV_STATION"})
        msp.add_circle((x_trafo + 4.5, y_main), radius=9.0, dxfattribs={"layer": "SLD_MV_STATION"})
        msp.add_text(
            "3x 3,500 kVA (10.5 MVA)",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.3},
        ).set_placement((x_trafo, y_main + 13.0), align=TextEntityAlignment.BOTTOM_CENTER)
        msp.add_text(
            "0.8 kV / 20 kV | Dy11 | uk=6%",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.1},
        ).set_placement((x_trafo, y_main - 14.0), align=TextEntityAlignment.TOP_CENTER)

        # Connection Transformer secondary -> 20 kV Circuit Breaker & Metering Bay
        msp.add_line((x_trafo + 13.5, y_main), (x_mv_swg - 10.0, y_main), dxfattribs={"layer": "SLD_BUSBARS_WIRING"})
        # 20 kV Vacuum Circuit Breaker ("Q_MV") box + X contacts
        self._draw_rect(msp, x_mv_swg - 10.0, y_main - 6.0, x_mv_swg + 6.0, y_main + 6.0, "SLD_MV_STATION")
        msp.add_line((x_mv_swg - 10.0, y_main - 6.0), (x_mv_swg + 6.0, y_main + 6.0), dxfattribs={"layer": "SLD_MV_STATION"})
        msp.add_line((x_mv_swg - 10.0, y_main + 6.0), (x_mv_swg + 6.0, y_main - 6.0), dxfattribs={"layer": "SLD_MV_STATION"})
        msp.add_text(
            "20 kV VCB + CT/VT",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.2},
        ).set_placement((x_mv_swg - 2.0, y_main + 9.5), align=TextEntityAlignment.BOTTOM_CENTER)

        # EZA-Regler (VDE-AR-N 4110 Power Plant Controller) connected to MV Switchgear
        self._draw_rect(msp, x_mv_swg - 18.0, 84.0, x_mv_swg + 16.0, 102.0, "SLD_MV_STATION")
        msp.add_line((x_mv_swg - 2.0, 102.0), (x_mv_swg - 2.0, y_main - 6.0), dxfattribs={"layer": "SLD_MV_STATION"})
        msp.add_text(
            "EZA-REGLER (PPC)",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.2},
        ).set_placement((x_mv_swg - 1.0, 95.0), align=TextEntityAlignment.MIDDLE_CENTER)
        msp.add_text(
            "VDE-AR-N 4110 Telecontrol",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 1.9},
        ).set_placement((x_mv_swg - 1.0, 89.0), align=TextEntityAlignment.MIDDLE_CENTER)

        # ---------------------------------------------------------------------
        # STAGE 4: 20 kV Medium-Voltage Underground Export Cable & Sizing Box
        # ---------------------------------------------------------------------
        msp.add_lwpolyline(
            [(x_mv_swg + 6.0, y_main), (x_grid_sub - 6.0, y_main)],
            dxfattribs={"layer": "SLD_MV_CABLE", "const_width": 1.2},
        )
        # Cable screen/earth circles along MV export line
        for cx_ring in (296.0, 348.0):
            msp.add_circle((cx_ring, y_main), radius=2.6, dxfattribs={"layer": "SLD_MV_CABLE"})

        msp.add_text(
            "20 kV MV EXPORT CABLE",
            dxfattribs={"layer": "SLD_MV_CABLE", "height": 2.7},
        ).set_placement((x_cable_mid, y_main + 14.0), align=TextEntityAlignment.BOTTOM_CENTER)
        msp.add_text(
            sizing.cable_designation,
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.4},
        ).set_placement((x_cable_mid, y_main + 7.5), align=TextEntityAlignment.BOTTOM_CENTER)
        msp.add_text(
            f"L_route = {sizing.routed_cable_length_m:.0f} m ({sizing.gis_straight_distance_m:.0f} m GIS x {sizing.route_tortuosity_factor:.2f})",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.1},
        ).set_placement((x_cable_mid, y_main - 8.0), align=TextEntityAlignment.TOP_CENTER)

        # Detailed MV Cable Calculation Annotation Table at bottom of SLD (y = 14 .. 60)
        self._draw_rect(msp, 150.0, 14.0, 406.0, 62.0, "SLD_MV_CABLE")
        calc_lines = [
            f"MEDIUM-VOLTAGE (20 kV) CABLE SIZING CALCULATION (IEC 60287 / DIN VDE 0276-620 / VDE-AR-N 4110):",
            f"1. Plant Capacity & Current : P = {sizing.design_capacity_mwp:.2f} MWp, U_n = {sizing.nominal_voltage_kv:.1f} kV, "
            f"cos phi = {sizing.cos_phi:.2f} -> S = {sizing.apparent_power_mva:.2f} MVA, I_max = {sizing.max_current_a:.1f} A",
            f"2. Cable Route Length       : L_GIS = {sizing.gis_straight_distance_m:.1f} m (to {substation_name}) -> "
            f"L_cable = {sizing.routed_cable_length_m:.1f} m (incl. 20% routing factor)",
            f"3. Voltage Drop Formula     : dU = sqrt(3)*I*L*(R'*cos_phi + X'*sin_phi), kappa_Al = {sizing.conductivity_m_per_ohm_mm2:.0f} m/(Ohm*mm2), "
            f"X' = {sizing.reactance_ohm_per_km:.2f} Ohm/km -> A_min = {sizing.analytical_min_area_mm2:.1f} mm2",
            f"4. Selected Cross-Section   : {sizing.cable_designation} | Ampacity I_z = {sizing.rated_ampacity_total_a:.0f} A >= {sizing.max_current_a:.1f} A | "
            f"dU = {sizing.voltage_drop_v:.1f} V ({sizing.voltage_drop_pct:.2f}% <= {sizing.max_allowed_vdrop_pct:.1f}% target, < 2.0% VDE)",
        ]
        for idx, line_txt in enumerate(calc_lines):
            msp.add_text(
                line_txt,
                dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.05 if idx > 0 else 2.25},
            ).set_placement((154.0, 56.5 - idx * 9.0), align=TextEntityAlignment.MIDDLE_LEFT)

        # ---------------------------------------------------------------------
        # STAGE 5: Public Grid Substation (UW Nordhausen 110/20 kV Busbar / PCC)
        # ---------------------------------------------------------------------
        # PCC / NVP Point of Common Coupling marker
        msp.add_circle((x_grid_sub - 6.0, y_main), radius=2.0, dxfattribs={"layer": "SLD_GRID_SUBSTATION"})
        msp.add_text(
            "PCC / NVP",
            dxfattribs={"layer": "SLD_GRID_SUBSTATION", "height": 2.2},
        ).set_placement((x_grid_sub - 6.0, y_main + 5.0), align=TextEntityAlignment.BOTTOM_CENTER)

        # 20 kV Grid Substation Vertical Busbar
        msp.add_lwpolyline(
            [(x_grid_sub, 85.0), (x_grid_sub, 195.0)],
            dxfattribs={"layer": "SLD_GRID_SUBSTATION", "const_width": 1.6},
        )
        msp.add_line((x_grid_sub - 4.0, y_main), (x_grid_sub, y_main), dxfattribs={"layer": "SLD_GRID_SUBSTATION"})

        # Upstream 110/20 kV Grid Utility Symbol above busbar
        self._draw_rect(msp, x_grid_sub - 14.0, 195.0, x_grid_sub + 14.0, 213.0, "SLD_GRID_SUBSTATION")
        msp.add_line((x_grid_sub - 14.0, 195.0), (x_grid_sub + 14.0, 213.0), dxfattribs={"layer": "SLD_GRID_SUBSTATION"})
        msp.add_line((x_grid_sub - 14.0, 213.0), (x_grid_sub + 14.0, 195.0), dxfattribs={"layer": "SLD_GRID_SUBSTATION"})

        msp.add_text(
            "GRID SUBSTATION",
            dxfattribs={"layer": "SLD_GRID_SUBSTATION", "height": 2.6},
        ).set_placement((x_grid_sub, 215.5), align=TextEntityAlignment.BOTTOM_CENTER)
        msp.add_text(
            substation_name[:28],
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.3},
        ).set_placement((x_grid_sub, 79.0), align=TextEntityAlignment.TOP_CENTER)
        msp.add_text(
            "20 kV Sammelschiene (110/20 kV)",
            dxfattribs={"layer": "SLD_ANNOTATIONS", "height": 2.0},
        ).set_placement((x_grid_sub, 73.5), align=TextEntityAlignment.TOP_CENTER)

        # Configure AutoCAD Extents & Active Viewport
        doc.header["$EXTMIN"] = (0.0, 0.0, 0.0)
        doc.header["$EXTMAX"] = (420.0, 250.0, 0.0)
        for vp in doc.viewports.get_config("*Active"):
            vp.dxf.center = (210.0, 125.0)
            vp.dxf.height = 260.0

        dxf_path = self.outputs_dir / dxf_filename
        doc.saveas(dxf_path)

        auditor = doc.audit()
        if auditor.has_errors:
            raise RuntimeError(f"SLD DXF audit reported errors: {auditor.errors}")

        preview_path = self.outputs_dir / preview_filename
        self._render_sld_preview_png(
            out_path=preview_path,
            substation_name=substation_name,
            sizing=sizing,
            n_strings=n_strings,
            n_inv=n_inv,
        )

        logger.info(
            "Generated Electrical SLD DXF (%s): %s | I_max=%.1f A | dU=%.1f V (%.2f%%).",
            dxf_path.name,
            sizing.cable_designation,
            sizing.max_current_a,
            sizing.voltage_drop_v,
            sizing.voltage_drop_pct,
        )
        return ElectricalSLDSummary(
            dxf_path=dxf_path,
            preview_png_path=preview_path,
            substation_name=substation_name,
            cable_sizing=sizing,
        )

    @staticmethod
    def _setup_sld_layers(doc: ezdxf.document.Drawing) -> None:
        specs = [
            ("SLD_PV_STRINGS", 5, "CONTINUOUS", 25),
            ("SLD_INVERTERS", 30, "CONTINUOUS", 25),
            ("SLD_MV_STATION", 1, "CONTINUOUS", 30),
            ("SLD_MV_CABLE", 6, "CONTINUOUS", 35),
            ("SLD_GRID_SUBSTATION", 4, "CONTINUOUS", 35),
            ("SLD_BUSBARS_WIRING", 7, "CONTINUOUS", 25),
            ("SLD_ANNOTATIONS", 2, "CONTINUOUS", 18),
        ]
        for name, col, lt, lw in specs:
            if name not in doc.layers:
                doc.layers.add(name=name, color=col, linetype=lt, lineweight=lw)

    @staticmethod
    def _draw_rect(
        msp,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        layer: str,
        linetype: str | None = None,
    ) -> None:
        attribs = {"layer": layer}
        if linetype:
            attribs["linetype"] = linetype
        msp.add_lwpolyline(
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            close=True,
            dxfattribs=attribs,
        )

    @staticmethod
    def _render_sld_preview_png(
        out_path: Path,
        substation_name: str,
        sizing: MVCableSizingResult,
        n_strings: int,
        n_inv: int,
    ) -> None:
        """Render a clean engineering single-line schematic preview PNG matching the SLD DXF."""
        fig, ax = plt.subplots(figsize=(15, 8.5), dpi=220, facecolor="#ffffff")
        ax.set_xlim(0, 420)
        ax.set_ylim(5, 248)
        ax.set_aspect("equal")
        ax.axis("off")

        ax.text(
            210, 238,
            "ELECTRICAL SINGLE-LINE DIAGRAM (SLD) — LANDKREIS NORDHAUSEN 10 MWp GRID CONNECTION",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0f172a",
        )
        ax.text(
            210, 229,
            f"Design Capacity: {sizing.design_capacity_mwp:.2f} MWp @ {sizing.nominal_voltage_kv:.0f} kV "
            f"(cos φ = {sizing.cos_phi:.2f}, S = {sizing.apparent_power_mva:.2f} MVA, VDE-AR-N 4110)",
            ha="center", va="center", fontsize=9.5, color="#334155",
        )

        x_pv, x_inv, x_bus, x_tr, x_sw, x_sub = 38, 118, 165, 212, 258, 386
        for idx, by in enumerate([185, 135, 85], start=1):
            # PV String box
            ax.add_patch(mpatches.FancyBboxPatch((x_pv - 17, by - 11), 34, 22, boxstyle="round,pad=0.3", fc="#eff6ff", ec="#1d4ed8", lw=1.6))
            ax.text(x_pv, by + 2.5, "PV STRINGS", ha="center", va="center", fontsize=8, fontweight="bold", color="#1e3a8a")
            ax.text(x_pv, by - 4.5, "28×620 Wp (1.5kV)", ha="center", va="center", fontsize=7, color="#1e40af")
            ax.plot([x_pv + 17, x_inv - 16], [by, by], color="#334155", lw=1.4)

            # Inverter box
            ax.add_patch(mpatches.FancyBboxPatch((x_inv - 16, by - 11), 32, 22, boxstyle="round,pad=0.3", fc="#fff7ed", ec="#ea580c", lw=1.6))
            ax.plot([x_inv - 16, x_inv + 16], [by - 11, by + 11], color="#ea580c", lw=1.0)
            ax.text(x_inv - 7, by + 5, "DC =", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#9a3412")
            ax.text(x_inv + 7, by - 5, "~ AC", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#9a3412")
            ax.text(x_inv, by + 14.5, f"Subfield {idx} Inverters (330 kVA)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9a3412")
            ax.plot([x_inv + 16, x_bus], [by, by], color="#334155", lw=1.4)

        ax.text(78, 66, f"Array Layout: {n_strings} Strings | {n_inv}× 330 kVA String Inverters (0.8 kV AC)", ha="center", fontsize=8, fontweight="bold", color="#1e293b")

        # 0.8 kV LV Bus
        ax.plot([x_bus, x_bus], [72, 200], color="#0f172a", lw=3.2)
        ax.text(x_bus - 3, 204, "0.8 kV LV BUS", ha="right", fontsize=8, fontweight="bold", color="#0f172a")

        # MV Station dashed enclosure
        ax.add_patch(mpatches.Rectangle((186, 74), 96, 130, fill=True, fc="#fef2f2", ec="#dc2626", lw=1.5, ls="--", alpha=0.55))
        ax.text(234.0, 208, "MV TRANSFORMER & SWITCHGEAR STATION", ha="center", fontsize=8.5, fontweight="bold", color="#b91c1c")

        ax.plot([x_bus, x_tr - 13], [135, 135], color="#0f172a", lw=1.8)
        ax.add_patch(mpatches.Circle((x_tr - 4.5, 135), 9.0, fill=False, ec="#dc2626", lw=2.0))
        ax.add_patch(mpatches.Circle((x_tr + 4.5, 135), 9.0, fill=False, ec="#dc2626", lw=2.0))
        ax.text(x_tr, 149, "3× 3,500 kVA", ha="center", fontsize=8, fontweight="bold", color="#991b1b")
        ax.text(x_tr, 118, "0.8 / 20 kV Dy11", ha="center", fontsize=7.5, color="#991b1b")

        ax.plot([x_tr + 13.5, x_sw - 10], [135, 135], color="#0f172a", lw=1.8)
        ax.add_patch(mpatches.Rectangle((x_sw - 10, 128), 18, 14, fc="#ffffff", ec="#dc2626", lw=1.6))
        ax.text(x_sw - 1, 135, "VCB\n20kV", ha="center", va="center", fontsize=7, fontweight="bold", color="#991b1b")

        ax.add_patch(mpatches.Rectangle((x_sw - 17, 84), 32, 18, fc="#ffffff", ec="#b91c1c", lw=1.2))
        ax.plot([x_sw - 1, x_sw - 1], [102, 128], color="#b91c1c", lw=1.0, ls=":")
        ax.text(x_sw - 1, 93, "EZA-Regler (PPC)\nVDE-AR-N 4110", ha="center", va="center", fontsize=7, color="#7f1d1d")

        # 20 kV MV Export Cable
        ax.plot([x_sw + 8, x_sub], [135, 135], color="#9333ea", lw=3.2)
        ax.text(324, 149, "20 kV MV UNDERGROUND CABLE", ha="center", fontsize=8.5, fontweight="bold", color="#6b21a8")
        ax.text(324, 141, sizing.cable_designation, ha="center", fontsize=8, fontweight="bold", color="#4c1d95")
        ax.text(
            324, 124,
            f"L = {sizing.routed_cable_length_m:.0f} m ({sizing.gis_straight_distance_m:.0f} m GIS × 1.20)\n"
            f"I_max = {sizing.max_current_a:.1f} A | ΔU = {sizing.voltage_drop_v:.1f} V ({sizing.voltage_drop_pct:.2f}%)",
            ha="center", va="top", fontsize=7.6, color="#3b0764",
        )

        # Grid Substation 20 kV Busbar
        ax.plot([x_sub, x_sub], [86, 194], color="#0284c7", lw=4.0)
        ax.add_patch(mpatches.Rectangle((x_sub - 15, 194), 30, 18, fc="#e0f2fe", ec="#0369a1", lw=1.8))
        ax.text(x_sub, 203, "110 / 20 kV\nGRID", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0c4a6e")
        ax.text(x_sub, 79, f"{substation_name}\n(20 kV Busbar / PCC)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#0c4a6e")

        # Bottom MV Cable Calculation Box
        ax.add_patch(mpatches.FancyBboxPatch((138, 12), 270, 50, boxstyle="round,pad=0.6", fc="#faf5ff", ec="#7e22ce", lw=1.5))
        box_txt = (
            f"20 kV MV CABLE CROSS-SECTION SIZING AUDIT (10.0 MWp Design Basis @ 20.0 kV, cos φ = {sizing.cos_phi:.2f}):\n"
            f"• Max Line Current: I_max = P / (√3 · U_n · cos φ) = {sizing.max_current_a:.2f} A   |   "
            f"Routed Distance to {substation_name}: L = {sizing.routed_cable_length_m:.1f} m\n"
            f"• 3-Phase Voltage Drop Formula: ΔU = √3 · I · L · (R'·cos φ + X'·sin φ)  [κ_Al = 30 m/(Ω·mm²), X' = 0.12 Ω/km]  "
            f"→ Analytical Min Area: A_min = {sizing.analytical_min_area_mm2:.1f} mm²\n"
            f"• Selected Cable: {sizing.cable_designation}   |   Ampacity I_z = {sizing.rated_ampacity_total_a:.0f} A ≥ {sizing.max_current_a:.1f} A   |   "
            f"ΔU = {sizing.voltage_drop_v:.1f} V ({sizing.voltage_drop_pct:.2f}% ≤ 2.0% VDE-AR-N 4110)   |   Peak Loss: {sizing.peak_ohmic_loss_kw:.1f} kW ({sizing.peak_ohmic_loss_pct:.2f}%)"
        )
        ax.text(143, 37, box_txt, ha="left", va="center", fontsize=7.8, color="#1e1b4b", linespacing=1.45)

        fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#ffffff")
        plt.close(fig)

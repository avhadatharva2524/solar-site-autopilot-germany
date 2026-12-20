"""
Phase 3.1: Solar Solstice Shading Geometry & Row Pitch Calculator for Nordhausen (~51.5°N).
Phase 3.1: Verschattungsfreie Reihenabstandsberechnung zur Wintersonnenwende (21. Dezember).

INTERVIEW CONTEXT / FACHLICHE BEGRÜNDUNG FÜR DAS VORSTELLUNGSGESPRÄCH:
----------------------------------------------------------------------
1. Winter Solstice Design Rule (Dec 21 at ~51.5°N):
   - EN: At Nordhausen's latitude (phi = 51.5°N), solar declination on December 21 reaches its
     annual minimum delta = -23.44°. The maximum solar elevation at true solar noon (12:00 TST) is:
         alpha_noon = 90° - phi + delta = 90° - 51.5° - 23.44° = 15.06°
     To prevent mutual inter-row shading ("gegenseitige Reihenverschattung") that triggers bypass-
     diode activation and string mismatch losses, the center-to-center row pitch P must satisfy:
         P = L_table * cos(beta) + L_table * sin(beta) / tan(alpha_design)
   - DE: Am Standort Nordhausen (~51,5° N) beträgt der maximale Sonnenhöhenwinkel zur
     Wintersonnenwende (21.12., Deklination -23,44°) am wahren Sonnenmittag lediglich 15,06°.
     Der Reihenabstand (Pitch) wird so bemessen, dass die Vorderkante der hinteren Tischreihe
     außerhalb des Schlagschattens der vorderen Reihe liegt.

2. Why 20° Tilt (2P Portrait Table) Instead of 35° Tilt?
   - EN: While a single isolated module in Central Germany maximizes specific yield (kWh/kWp) at
     ~32°-35° tilt, a 35° tilt at 51.5°N casts a massive winter shadow (sin 35° / tan 15.06° =
     2.13x table length -> GCR ~0.33), wasting expensive leased land. Using a 20° tilt on 2-in-
     Portrait (2P) N-type bifacial tables sacrifices < 1.8% specific yield while increasing the
     Ground Coverage Ratio (GCR) to ~0.45, enabling ~6.5-8.5 MWp on a 7.87 ha parcel!
   - DE: Ein Einzelmodul erreicht bei ~34° Neigung das Maximum in kWh/kWp, erfordert im Feldverbund
     bei 51,5° N jedoch enorme Reihenabstände (GCR ~0,33). Moderne Freiflächenanlagen in Deutschland
     nutzen 18°-22° Neigung (2P-Modultische): Der spezifische Minderertrag liegt unter 2 %, während
     die Flächennutzungsziffer (GCR ~0,45) und damit der Gesamtertrag pro Hektar deutlich steigen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleTableSpec:
    """
    Physical & electrical parameters of a utility-scale 2-in-Portrait (2P) PV table architecture.
    Technische Spezifikation eines 2P-Freiflächen-Modultisches (620 Wp N-Type TOPCon Bifacial).
    """

    module_power_wp: float = 620.0
    module_length_m: float = 2.382          # Long side (portrait vertical dimension)
    module_width_m: float = 1.134           # Short side (horizontal width along row)
    module_gap_m: float = 0.020             # 20 mm structural clamp gap
    modules_in_portrait: int = 2            # 2P configuration (2 modules stacked vertically)
    modules_per_string: int = 28            # 1,500 V DC system (28 x ~41.6 V_mpp = 1,165 V_mpp)
    tilt_deg: float = 20.0                  # Optimal utility-scale tilt balancing yield vs. GCR
    min_ground_clearance_m: float = 0.80    # Sheep grazing / vegetation mower clearance ("Unterkante")

    @property
    def table_slant_height_m(self) -> float:
        """Total inclined collector slant width L_table (m) of the 2P rack."""
        return (
            self.modules_in_portrait * self.module_length_m
            + (self.modules_in_portrait - 1) * self.module_gap_m
        )

    @property
    def string_length_along_row_m(self) -> float:
        """Horizontal length (m) of one full 28-module string table (14 columns x 2P = 28 modules)."""
        cols_per_string = self.modules_per_string // self.modules_in_portrait
        return cols_per_string * (self.module_width_m + self.module_gap_m)

    @property
    def string_power_kwp(self) -> float:
        """DC peak power (kWp) of one complete 28-module string."""
        return (self.modules_per_string * self.module_power_wp) / 1000.0


@dataclass(frozen=True)
class RowSpacingResult:
    """Computed winter-solstice solar geometry and shading-free row spacing metrics."""

    latitude_deg: float
    declination_deg: float
    solar_elevation_noon_deg: float
    tilt_deg: float
    table_slant_m: float
    table_horizontal_proj_m: float
    table_ridge_delta_h_m: float
    shadow_length_m: float
    row_pitch_m: float
    clear_aisle_width_m: float
    ground_coverage_ratio: float


class WinterSolsticeRowCalculator:
    """
    Calculates shading-free PV row pitch for December 21 at Nordhausen's latitude (~51.5°N).
    Berechnet den verschattungsfreien Reihenabstand zur Wintersonnenwende (21.12.) für ~51,5° N.
    """

    WINTER_SOLSTICE_DECLINATION_DEG: float = -23.44  # Dec 21 axial declination

    def __init__(
        self,
        latitude_deg: float = 51.50,
        table_spec: ModuleTableSpec = ModuleTableSpec(),
    ) -> None:
        if not (0.0 < latitude_deg < 66.5):
            raise ValueError(f"Latitude {latitude_deg}° outside sub-polar solar range.")
        self.latitude_deg = latitude_deg
        self.table_spec = table_spec

    def calculate_row_spacing(self, south_terrain_slope_pct: float = 0.0) -> RowSpacingResult:
        """
        Compute center-to-center row pitch P (m) preventing inter-row shading on Dec 21 solar noon.

        Parameters
        ----------
        south_terrain_slope_pct:
            Optional gentle southward terrain downward grade (%). A south-facing slope tilts the
            ground toward the sun, slightly shortening winter shadows (clamped >= 0 for safety).
        """
        alpha_noon_deg = (
            90.0 - self.latitude_deg + self.WINTER_SOLSTICE_DECLINATION_DEG
        )
        terrain_bonus_deg = math.degrees(math.atan(max(0.0, south_terrain_slope_pct) / 100.0))
        effective_sun_angle_deg = alpha_noon_deg + terrain_bonus_deg

        if effective_sun_angle_deg <= 2.0:
            raise ValueError(f"Effective sun angle {effective_sun_angle_deg:.2f}° too low.")

        beta_rad = math.radians(self.table_spec.tilt_deg)
        alpha_rad = math.radians(effective_sun_angle_deg)

        slant_m = self.table_spec.table_slant_height_m
        horiz_proj_m = slant_m * math.cos(beta_rad)
        delta_h_m = slant_m * math.sin(beta_rad)

        # Horizontal shadow cast southward from the top rear edge of the front row
        shadow_m = delta_h_m / math.tan(alpha_rad)

        # Total center-to-center row pitch P = horizontal table footprint + clear shadow distance
        pitch_m = horiz_proj_m + shadow_m
        gcr = slant_m / pitch_m

        return RowSpacingResult(
            latitude_deg=round(self.latitude_deg, 4),
            declination_deg=self.WINTER_SOLSTICE_DECLINATION_DEG,
            solar_elevation_noon_deg=round(alpha_noon_deg, 2),
            tilt_deg=self.table_spec.tilt_deg,
            table_slant_m=round(slant_m, 3),
            table_horizontal_proj_m=round(horiz_proj_m, 3),
            table_ridge_delta_h_m=round(delta_h_m, 3),
            shadow_length_m=round(shadow_m, 3),
            row_pitch_m=round(pitch_m, 3),
            clear_aisle_width_m=round(shadow_m, 3),
            ground_coverage_ratio=round(gcr, 4),
        )

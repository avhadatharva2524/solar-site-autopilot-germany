"""
Centralized Configuration & Regulatory Parameters for Landkreis Nordhausen PV Pipeline.
Zentrale Konfiguration & regulatorische Parameter für die FF-PV-Planung im Landkreis Nordhausen.

INTERVIEW CONTEXT / HINTERGRUND FÜR DAS VORSTELLUNGSGESPRÄCH:
-------------------------------------------------------------
1. Coordinate Reference System (EPSG:25832 - ETRS89 / UTM Zone 32N):
   - EN: Official German surveying and cadastral CRS adopted by Thuringia (TLBG / AdV).
     Metric units (meters) are mandatory for exact spatial buffers (500 m), parcel areas (ha),
     and raster slope calculation (dz/dx, dz/dy). Using Web Mercator (EPSG:3857) at 51.5°N
     would inflate linear distances by ~1/cos(51.5°) = 1.61x and areas by ~2.58x!
   - DE: Amtliches Lagereferenzsystem des Freistaats Thüringen (TLBG). Metrische Koordinaten
     sind zwingend erforderlich für rechtssichere Pufferzonen (500 m Siedlungsabstand),
     Flächengrößen (Hektar) und Hangneigungsberechnungen aus dem DGM.

2. Settlement Buffer (500 m) / Siedlungsabstand (500 m):
   - EN: Based on Thuringian spatial planning guidelines (Landesentwicklungsplan Thüringen -
     LEP Thüringen 2025 & Regionalplan Nordthüringen). Prevents visual encirclement
     ("Umzingelungswirkung"), optical glare hazards ("Blendwirkung"), and municipal opposition
     during the urban land-use planning procedure ("Bauleitplanung / Vorhabenbezogener B-Plan").
   - DE: Abgeleitet aus den Vorgaben des Landesentwicklungsplans (LEP) Thüringen sowie des
     Regionalplans Nordthüringen zum Schutz von Ortslagen vor optischer Bedrängung,
     Umzingelungseffekten und Blendwirkung im Rahmen der kommunalen Bauleitplanung (§ 2 BauGB).

3. Maximum Slope (15%) / Maximale Hangneigung (15%):
   - EN: Above 15% (~8.53°), standard hydraulic pile-driving rigs (e.g., Gayk HRE) reach
     tipping/traction safety limits, earthwork/grading CAPEX escalates disproportionately,
     and soil erosion danger on Thuringian Loess/Buntsandstein soils increases sharply during
     heavy rain events (water management approval issue with Untere Wasserbehörde).
   - DE: Oberhalb von 15 % (~8,53°) erreichen Rammgeräte für Rammprofile ihre technische
     Standsicherheitsgrenze, Erdbau- und Gründungskosten steigen überproportional an und
     das Bodenerosionsrisiko (Starkregenabfluss auf Löss-/Buntsandsteinböden) erschwert die
     wasserrechtliche Genehmigung erheblich.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


# =============================================================================
# Directory Paths / Projektverzeichnisse
# =============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
DOCS_DIR: Path = PROJECT_ROOT / "docs"


# =============================================================================
# Coordinate Reference Systems / Koordinatenreferenzsysteme
# =============================================================================
TARGET_CRS: str = "EPSG:25832"  # ETRS89 / UTM zone 32N (metric, official Thuringia CRS)
TARGET_EPSG: int = 25832
WGS84_CRS: str = "EPSG:4326"    # Geographic coordinates (lon/lat) for Overpass & PVGIS APIs
WGS84_EPSG: int = 4326


@dataclass(frozen=True)
class StudyAreaConfig:
    """
    Geographic definition of the study corridor in Landkreis Nordhausen (Thuringia).
    Geografische Abgrenzung des Untersuchungsraums im Landkreis Nordhausen (Thüringen).

    Covers / Umfasst:
    - Nordhausen (center ~51.505°N, 10.791°E), Werther, Sundhausen, Bielen, Görsbach,
      Urbach, Heringen/Helme.
    - A38 motorway ("Südharzautobahn" Göttingen–Halle) & double-track Halle–Kassel railway
      (privileged PV corridors under § 35 Abs. 1 Nr. 8b BauGB and § 37 Abs. 1 Nr. 2c EEG).
    - Geomorphological gradient from Südharz foothills in the north (steep slopes > 15%),
      across the Goldene Aue agricultural terrace, to Windleite hills in the south.
    """

    region_name: str = "Landkreis Nordhausen (Thüringen)"
    ags_code: str = "16062"  # Amtlicher Gemeindeschlüssel (Kreisschlüssel Nordhausen)
    center_lat: float = 51.5050
    center_lon: float = 10.7910

    # Bounding Box in WGS84: (min_lon, min_lat, max_lon, max_lat)
    # ~19.4 km (E-W) x 15.6 km (N-S) core development corridor in Landkreis Nordhausen
    bbox_wgs84: Tuple[float, float, float, float] = (10.6600, 51.4200, 10.9400, 51.5600)

    # DGM raster resolution in meters (25m = Copernicus/EU-DEM & regional screening standard)
    # DE: 25m Rasterauflösung bietet optimale Balance zwischen Hangneigungsgenauigkeit für
    # 5-10 MWp Flächen (~6-12 ha = 100-190 Pixel pro Fläche) und Rechengeschwindigkeit.
    dgm_resolution_m: float = 25.0


@dataclass(frozen=True)
class APIEndpoints:
    """
    External Open-Data Geospatial & Energy API Endpoints with primary/backup URLs.
    Externe Open-Data-Endpunkte (Geoportal Thüringen, TLUBN, OSM Overpass, PVGIS).
    """

    # 1. Geoportal Thüringen (TLBG / GDI-Th) Official Open-Data WFS & WCS Services
    # Licensed under Creative Commons BY 4.0 / Datenlizenz Deutschland (dl-de/by-2-0)
    tlbg_dgm_wcs_url: str = (
        "https://www.geoproxy.geoportal-th.de/geoproxy/services/DGM"
    )
    tlbg_atkis_wfs_url: str = (
        "https://www.geoproxy.geoportal-th.de/geoproxy/services/adv_atkis_wfs"
    )
    tlllr_fieldblocks_wfs_url: str = (
        "https://www.geoproxy.geoportal-th.de/geoproxy/services/agrar/feldblock_wfs"
    )

    # 2. TLUBN (Thüringer Landesamt für Umwelt, Bergbau und Naturschutz) Schutzgebiete WFS
    tlubn_protected_wfs_url: str = (
        "https://www.geoproxy.geoportal-th.de/geoproxy/services/schutzgeb_wfs"
    )

    # 3. OpenStreetMap Overpass API (High-availability community mirror + official main server)
    overpass_urls: Tuple[str, ...] = (
        "https://overpass.private.coffee/api/interpreter",
        "https://overpass-api.de/api/interpreter",
    )

    # 4. EU-DEM 25m Open Topo Data API (Secondary real elevation API if TLBG WCS is unavailable)
    opentopodata_eudem_url: str = "https://api.opentopodata.org/v1/eudem25m"

    # 5. EU JRC PVGIS v5.2 Typical Meteorological Year (TMY) API (for Phase 4)
    pvgis_tmy_url: str = "https://re.jrc.ec.europa.eu/api/v5_2/tmy"

    # HTTP Timeout settings (seconds) so unresponsive WFS servers smoothly trigger fallbacks
    connect_timeout_s: int = 8
    read_timeout_s: int = 20


@dataclass(frozen=True)
class ScreeningCriteriaConfig:
    """
    GIS Hard Exclusions and Soft Multi-Criteria Decision Analysis (MCDA) Parameters.
    Harte Ausschlusskriterien (Weißflächenanalyse) und weiche Bewertungskriterien (Scoring).
    """

    # Hard Constraints (Exclusions) / Harte Ausschlusskriterien
    settlement_buffer_m: float = 500.0   # LEP Thüringen / Regionalplan Nordthüringen
    max_slope_pct: float = 15.0          # Technical ramming & soil erosion limit
    min_viable_plot_ha: float = 2.0      # Minimum technical fragment filter after clipping

    # Soft Constraints (Scoring Thresholds) / Weiche Standortfaktoren
    bonus_contiguous_area_ha: float = 5.0        # >= 5 ha needed for 5-10 MWp economy of scale
    optimal_aspect_min_deg: float = 135.0        # South-East (SE)
    optimal_aspect_max_deg: float = 225.0        # South-West (SW)
    transport_corridor_max_dist_m: float = 2000.0  # < 2 km to A38 motorway or railway
    substation_max_dist_m: float = 3000.0        # < 3 km to nearest MV/HV substation (UW)

    # MCDA Weights (sum = 1.00) / Gewichtungsfaktoren der Nutzwertanalyse
    weight_grid_proximity: float = 0.35          # Grid connection CAPEX is decisive in 5-10 MWp!
    weight_area_size: float = 0.25               # Scale efficiency (5-10 MWp target fit)
    weight_transport_corridor: float = 0.25      # EEG/BauGB privilege & construction logistics
    weight_south_orientation: float = 0.15       # Specific yield & reduced earthwork shading


@dataclass(frozen=True)
class PlantDesignConfig:
    """
    Target 5-10 MWp Plant Engineering Parameters (used across Phases 3, 4, 5).
    Technische Auslegungsparameter der 5-10 MWp Freiflächenanlage.
    """

    target_capacity_mwp: float = 10.0
    min_capacity_mwp: float = 5.0
    mv_voltage_kv: float = 20.0  # Standard German medium-voltage distribution grid (20 kV)
    cos_phi: float = 0.95        # VDE-AR-N 4110 reactive power capability requirement


# Singleton configuration instances / Globale Konfigurationsinstanzen
STUDY_AREA = StudyAreaConfig()
API_ENDPOINTS = APIEndpoints()
SCREENING_CRITERIA = ScreeningCriteriaConfig()
PLANT_DESIGN = PlantDesignConfig()

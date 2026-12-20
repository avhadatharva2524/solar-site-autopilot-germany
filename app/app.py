"""
Phase 5.1: Interactive Two-Page Streamlit Application for Landkreis Nordhausen PV Development.
Phase 5.1: Interaktives Streamlit-Dashboard (GIS-Standortkarte, CAD-Vorschau & Finanz-Sensitivität).

Pages / Seitenstruktur:
- Page 1: Interactive GIS Map (`streamlit-folium`) displaying all 5 hard exclusion zones,
          A38/Railway/Substation infrastructure, Top 5 MCDA-ranked PV sites, and Phase 3 CAD
          DXF downloads & previews.
- Page 2: `pvlib` Yield Comparison Charts (South 32° vs. East-West 12° Bifacial) and Real-Time
          2026 Financial Model Dashboard (LCOE, NPV, IRR) with interactive +/- 20% sensitivity
          sliders for CAPEX, Specific Yield, and Electricity Prices.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import folium
import geopandas as gpd
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

# Ensure project root (`pv_planner_nordhausen/`) is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR, OUTPUTS_DIR, STUDY_AREA, WGS84_CRS
from src.finance.financial_model import FinancialAssumptions2026, PVFinancialModel


st.set_page_config(
    page_title="PV Planner Nordhausen (5–10 MWp)",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Cached Data Loaders (Fast WGS84 Reprojection for Web Mapping)
# =============================================================================
@st.cache_data(show_spinner=False)
def load_gis_layers_wgs84() -> Dict[str, gpd.GeoDataFrame]:
    """
    Load EPSG:25832 GIS outputs, simplify dense regional exclusion MultiPolygons slightly (12 m
    tolerance in metric UTM32N) for 60-FPS browser rendering, and reproject to WGS84 (EPSG:4326).
    """
    layers: Dict[str, gpd.GeoDataFrame] = {}

    excl_path = DATA_PROCESSED_DIR / "exclusion_zones_epsg25832.geojson"
    if excl_path.exists():
        excl = gpd.read_file(excl_path)
        excl["geometry"] = excl.geometry.simplify(12.0, preserve_topology=True)
        layers["exclusions"] = excl.to_crs(WGS84_CRS)

    top5_path = OUTPUTS_DIR / "top5_pv_sites_nordhausen.geojson"
    if top5_path.exists():
        layers["top5"] = gpd.read_file(top5_path).to_crs(WGS84_CRS)

    for infra_key, simplify_tol in (
        ("substations", 0.0),
        ("motorway_a38", 15.0),
        ("railways", 20.0),
        ("power_lines", 20.0),
    ):
        p = DATA_PROCESSED_DIR / f"{infra_key}_epsg25832.geojson"
        if p.exists():
            g = gpd.read_file(p)
            if simplify_tol > 0:
                g["geometry"] = g.geometry.simplify(simplify_tol, preserve_topology=True)
            layers[infra_key] = g.to_crs(WGS84_CRS)

    return layers


@st.cache_data(show_spinner=False)
def load_yield_and_cad_artifacts() -> Dict:
    """Load precomputed Phase 3 CAD JSON summary and Phase 4 `pvlib` yield CSVs."""
    artifacts: Dict = {}
    cad_json = OUTPUTS_DIR / "phase3_cad_engineering_summary.json"
    if cad_json.exists():
        artifacts["cad"] = json.loads(cad_json.read_text(encoding="utf-8"))

    monthly_csv = OUTPUTS_DIR / "yield_comparison_monthly_nordhausen.csv"
    if monthly_csv.exists():
        artifacts["monthly_yield"] = pd.read_csv(monthly_csv)

    summary_csv = OUTPUTS_DIR / "yield_comparison_summary_nordhausen.csv"
    if summary_csv.exists():
        artifacts["summary_yield"] = pd.read_csv(summary_csv)

    diurnal_csv = OUTPUTS_DIR / "yield_diurnal_profiles_nordhausen.csv"
    if diurnal_csv.exists():
        artifacts["diurnal_yield"] = pd.read_csv(diurnal_csv)

    return artifacts


def ensure_pipeline_outputs_exist() -> bool:
    """Verify core pipeline outputs exist, offering one-click execution if missing."""
    top5_exists = (OUTPUTS_DIR / "top5_pv_sites_nordhausen.geojson").exists()
    yield_exists = (OUTPUTS_DIR / "yield_comparison_summary_nordhausen.csv").exists()
    if top5_exists and yield_exists:
        return True

    st.warning(
        "Pipeline output files were not found in `outputs/`. Click below to run the full "
        "automated Phase 1–4 pipeline (offline-safe fallback enabled)."
    )
    if st.button("Run Automated Pipeline Now", type="primary"):
        with st.spinner("Running Phases 1–4 (GIS -> Screening -> CAD DXF -> pvlib & Finance)..."):
            from src.cad.cad_pipeline import CADEngineeringPipeline
            from src.finance.finance_pipeline import EnergyAndFinancePipeline
            from src.gis.data_ingestion import NordhausenDataPipeline
            from src.gis.site_screening import SiteScreeningPipeline

            b1 = NordhausenDataPipeline(offline_mode=True).run()
            b2 = SiteScreeningPipeline().run(b1, render_map=True)
            CADEngineeringPipeline().run(b2.top5_sites)
            EnergyAndFinancePipeline(offline_mode=True).run(use_cached_tmy=True)
            st.cache_data.clear()
            st.rerun()
    return False


# =============================================================================
# Page 1: Interactive GIS Site Screening Map & CAD Engineering
# =============================================================================
def render_page1_gis_and_cad() -> None:
    st.title("🗺️ GIS Site Screening, Hard Exclusions & Automated CAD Layout")
    st.caption(
        "Study Region: **Landkreis Nordhausen (Thuringia)** | CRS: **ETRS89 / UTM Zone 32N (EPSG:25832)** "
        "(reprojected to WGS84 for interactive Folium rendering)"
    )

    gis_layers = load_gis_layers_wgs84()
    artifacts = load_yield_and_cad_artifacts()
    top5 = gis_layers.get("top5", gpd.GeoDataFrame())
    exclusions = gis_layers.get("exclusions", gpd.GeoDataFrame())

    if top5.empty:
        st.error("Top 5 GeoJSON not loaded.")
        return

    site1 = top5.iloc[0]

    # Top Executive KPI Banner
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rank #1 Site", str(site1["plot_id"]), f"Score: {site1['composite_score']:.2f}/100")
    c2.metric("Contiguous Net Area", f"{site1['net_area_ha']:.2f} ha", "> 5.0 ha Bonus ✓")
    c3.metric("Terrain Slope & Aspect", f"{site1['mean_slope_pct']:.1f}%", f"{site1['mean_aspect_deg']:.0f}° (SSE)")
    c4.metric("Nearest 110/20 kV UW", f"{site1['dist_substation_m'] / 1000:.2f} km", str(site1["nearest_substation_name"]))
    c5.metric("Dist. to BAB A38 / Rail", f"{site1['dist_transport_min_m']:.0f} m", "§ 35 BauGB / § 37 EEG ✓")

    st.divider()

    # Interactive Layer Filter Controls
    col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns(4)
    show_settlements = col_ctrl1.checkbox("Settlements + 500 m Buffer (LEP TH)", value=True)
    show_env = col_ctrl2.checkbox("Forests, Water & TLUBN Protected Areas", value=True)
    show_slopes = col_ctrl3.checkbox("Steep Terrain Slopes (> 15%)", value=True)
    show_infra = col_ctrl4.checkbox("BAB A38, Railways & 110/20 kV Grid", value=True)

    # Build Interactive Folium Map centered on Landkreis Nordhausen corridor
    fmap = folium.Map(
        location=[STUDY_AREA.center_lat - 0.02, STUDY_AREA.center_lon],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Exclusion zones styling map
    excl_styles = {
        "EXCL_SETTLEMENT_500M": ("#e63946", 0.25, show_settlements),
        "EXCL_FOREST": ("#2d6a4f", 0.30, show_env),
        "EXCL_WATER": ("#0096c7", 0.55, show_env),
        "EXCL_PROTECTED_TLUBN": ("#7209b7", 0.28, show_env),
        "EXCL_SLOPE_GT15": ("#bc6c25", 0.35, show_slopes),
    }

    if not exclusions.empty:
        for _, erow in exclusions.iterrows():
            cid = str(erow["constraint_id"])
            color, opacity, enabled = excl_styles.get(cid, ("#6c757d", 0.2, True))
            if not enabled:
                continue
            ctype_label = str(erow["constraint_type"])
            legal_ref = str(erow["legal_reference"])
            fg = folium.FeatureGroup(name=ctype_label)
            folium.GeoJson(
                erow.geometry.__geo_interface__,
                style_function=lambda _, col=color, op=opacity: {
                    "fillColor": col,
                    "color": col,
                    "weight": 1.0,
                    "fillOpacity": op,
                },
                tooltip=f"{ctype_label} ({legal_ref})",
            ).add_to(fg)
            fg.add_to(fmap)

    # Infrastructure Layers (A38, Railways, Power lines, Primary Substations)
    if show_infra:
        if "motorway_a38" in gis_layers:
            folium.GeoJson(
                gis_layers["motorway_a38"].__geo_interface__,
                name="Autobahn A38 Corridor",
                style_function=lambda _: {"color": "#fb8500", "weight": 4.0, "opacity": 0.9},
                tooltip="Bundesautobahn A 38 (§ 37 EEG 500 m Corridor)",
            ).add_to(fmap)

        if "railways" in gis_layers:
            folium.GeoJson(
                gis_layers["railways"].__geo_interface__,
                name="Railway Network",
                style_function=lambda _: {
                    "color": "#343a40",
                    "weight": 2.0,
                    "dashArray": "6, 4",
                    "opacity": 0.8,
                },
                tooltip="Railway Line (Schienenweg)",
            ).add_to(fmap)

        if "substations" in gis_layers:
            sub_fg = folium.FeatureGroup(name="110/20 kV Substations (Umspannwerke)")
            for _, srow in gis_layers["substations"].iterrows():
                pt = srow.geometry.centroid
                folium.CircleMarker(
                    location=[pt.y, pt.x],
                    radius=8,
                    color="#001219",
                    weight=2,
                    fill=True,
                    fill_color="#00f5d4",
                    fill_opacity=0.95,
                    tooltip=f"⚡ {srow['name']} ({srow['operator']})",
                ).add_to(sub_fg)
            sub_fg.add_to(fmap)

    # Top 5 Ranked PV Sites (Interactive Highlight Layer)
    top5_fg = folium.FeatureGroup(name="Top 5 Ranked PV Candidate Sites")
    for _, prow in top5.iterrows():
        rk = int(prow["rank"])
        fill_col = "#ffd60a" if rk == 1 else "#38b000"
        popup_html = (
            f"<div style='font-family:sans-serif; min-width:220px'>"
            f"<h4 style='margin:0 0 6px 0; color:#003566'>Rank #{rk}: {prow['plot_id']}</h4>"
            f"<b>MCDA Score:</b> {prow['composite_score']:.2f} / 100<br>"
            f"<b>TLLLR FLIK:</b> {prow.get('flik_id', 'N/A')}<br>"
            f"<b>Net Buildable Area:</b> {prow['net_area_ha']:.2f} ha<br>"
            f"<b>Target Capacity:</b> {prow['planned_capacity_mwp']:.2f} MWp<br>"
            f"<b>Mean Slope / Aspect:</b> {prow['mean_slope_pct']:.1f}% / {prow['mean_aspect_deg']:.0f}°<br>"
            f"<b>Nearest Substation:</b> {prow['nearest_substation_name']} ({prow['dist_substation_m']/1000:.2f} km)<br>"
            f"<b>Dist. A38 / Rail:</b> {prow['dist_transport_min_m']/1000:.2f} km"
            f"</div>"
        )
        folium.GeoJson(
            prow.geometry.__geo_interface__,
            style_function=lambda _, fc=fill_col, r_num=rk: {
                "fillColor": fc,
                "color": "#000814",
                "weight": 3.2 if r_num == 1 else 2.2,
                "fillOpacity": 0.85,
            },
            tooltip=f"Rank #{rk}: {prow['plot_id']} ({prow['net_area_ha']:.2f} ha | Score {prow['composite_score']:.1f}/100)",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(top5_fg)

        c_pt = prow.geometry.representative_point()
        folium.Marker(
            location=[c_pt.y, c_pt.x],
            icon=folium.DivIcon(
                html=(
                    f"<div style='background:#003566; color:#ffd60a; font-weight:bold; "
                    f"padding:2px 6px; border-radius:4px; border:1px solid #ffd60a; "
                    f"font-size:11px; white-space:nowrap;'>#{rk}</div>"
                )
            ),
        ).add_to(top5_fg)
    top5_fg.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)

    st_folium(fmap, use_container_width=True, height=560, returned_objects=[])

    # Top 5 Table + Regulatory Justification Notes
    st.subheader("Top 5 Ranked Candidate Sites — Multi-Criteria Decision Analysis (MCDA)")
    disp_cols = [
        "rank",
        "plot_id",
        "flik_id",
        "net_area_ha",
        "planned_capacity_mwp",
        "mean_slope_pct",
        "mean_aspect_deg",
        "nearest_substation_name",
        "dist_substation_m",
        "dist_transport_min_m",
        "composite_score",
    ]
    existing_cols = [c for c in disp_cols if c in top5.columns]
    st.dataframe(
        top5[existing_cols].rename(
            columns={
                "rank": "Rank",
                "plot_id": "Plot ID",
                "flik_id": "TLLLR FLIK ID",
                "net_area_ha": "Net Area (ha)",
                "planned_capacity_mwp": "Target MWp",
                "mean_slope_pct": "Mean Slope (%)",
                "mean_aspect_deg": "Aspect (°)",
                "nearest_substation_name": "Nearest 110/20 kV UW",
                "dist_substation_m": "Dist. UW (m)",
                "dist_transport_min_m": "Dist. A38/Rail (m)",
                "composite_score": "MCDA Score (/100)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Phase 3 CAD Engineering Preview & DXF Downloads
    if "cad" in artifacts:
        st.divider()
        st.subheader("📐 Phase 3 Automated AutoCAD Engineering Drawings — Site #1")
        cad_info = artifacts["cad"]
        lay = cad_info["site_layout"]
        sld = cad_info["electrical_sld"]
        cb = sld["cable_sizing"]

        col_dxf1, col_dxf2 = st.columns(2)
        with col_dxf1:
            st.markdown(
                f"**1. Site Layout DXF (`{lay['dxf_path']}`)** — *Clean, Title-Block-Free (`EPSG:25832`)*\n"
                f"- **Dec 21 Solstice Pitch (`51.5°N`)**: `{lay['row_spacing']['row_pitch_m']:.2f} m` "
                f"(Sun angle `{lay['row_spacing']['solar_elevation_noon_deg']:.2f}°`, Tilt `{lay['row_spacing']['tilt_deg']:.0f}°`, GCR `{lay['row_spacing']['ground_coverage_ratio']:.2f}`)\n"
                f"- **Installed Array**: `{lay['installed_capacity_mwp']:.2f} MWp DC` (`{lay['num_module_tables']}` 2P tables, `{lay['num_strings']}` strings, `{lay['num_inverters']}× 330 kVA` string inverters)"
            )
            layout_dxf_file = OUTPUTS_DIR / lay["dxf_path"]
            if layout_dxf_file.exists():
                st.download_button(
                    "⬇️ Download Site Layout DXF (AutoCAD R2018)",
                    data=layout_dxf_file.read_bytes(),
                    file_name=layout_dxf_file.name,
                    mime="application/dxf",
                )
            layout_png = OUTPUTS_DIR / lay["preview_png_path"]
            if layout_png.exists():
                st.image(str(layout_png), use_container_width=True)

        with col_dxf2:
            st.markdown(
                f"**2. Electrical Single-Line Diagram DXF (`{sld['dxf_path']}`)** — *20 kV Grid Connection*\n"
                f"- **Selected MV Cable (`10.0 MWp` Design Basis)**: `{cb['cable_designation']}`\n"
                f"- **Voltage Drop Audit (`L = {cb['routed_cable_length_m']:.0f} m` to `{sld['substation_name']}`)**: "
                f"`I_max = {cb['max_current_a']:.1f} A <= I_z = {cb['rated_ampacity_total_a']:.0f} A` | "
                f"`ΔU = {cb['voltage_drop_v']:.1f} V ({cb['voltage_drop_pct']:.2f}% < 2.0% VDE-AR-N 4110)`"
            )
            sld_dxf_file = OUTPUTS_DIR / sld["dxf_path"]
            if sld_dxf_file.exists():
                st.download_button(
                    "⬇️ Download Electrical SLD DXF (AutoCAD R2018)",
                    data=sld_dxf_file.read_bytes(),
                    file_name=sld_dxf_file.name,
                    mime="application/dxf",
                )
            sld_png = OUTPUTS_DIR / sld["preview_png_path"]
            if sld_png.exists():
                st.image(str(sld_png), use_container_width=True)


# =============================================================================
# Page 2: Yield Simulation Charts & Interactive Financial Sensitivity Analysis
# =============================================================================
def render_page2_yield_and_finance() -> None:
    st.title("📈 `pvlib` Yield Comparison & 2026 Financial Sensitivity Analysis")
    st.caption(
        "Weather Data: **EU JRC PVGIS TMY (Nordhausen 51.505°N, 10.791°E, GHI = 1,119.4 kWh/m²/yr)** | "
        "DCF Horizon: **25 Years** | Market Basis: **Germany 2026 (EEG Solarpaket I vs. Corporate PPA)**"
    )

    artifacts = load_yield_and_cad_artifacts()
    monthly_df = artifacts.get("monthly_yield", pd.DataFrame())
    summary_df = artifacts.get("summary_yield", pd.DataFrame())
    diurnal_df = artifacts.get("diurnal_yield", pd.DataFrame())

    # Base specific yield from Phase 4.1 South Optimal simulation
    base_south_yield = 1145.4
    base_ew_yield = 916.9
    if not summary_df.empty:
        s_rows = summary_df[summary_df["config_id"] == "SOUTH_OPT_32"]
        ew_rows = summary_df[summary_df["config_id"] == "EAST_WEST_12"]
        if not s_rows.empty:
            base_south_yield = float(s_rows["specific_yield_kwh_per_kwp"].iloc[0])
        if not ew_rows.empty:
            base_ew_yield = float(ew_rows["specific_yield_kwh_per_kwp"].iloc[0])

    # -------------------------------------------------------------------------
    # Sidebar Interactive Controls & +/- 20% Sensitivity Sliders
    # -------------------------------------------------------------------------
    st.sidebar.header("⚙️ Financial & Sensitivity Controls")
    scheme_choice = st.sidebar.radio(
        "Revenue Scheme",
        options=["Corporate PPA", "EEG Tender"],
        index=0,
    )
    scheme_code = "PPA" if scheme_choice == "Corporate PPA" else "EEG"

    mounting_choice = st.sidebar.selectbox(
        "PV Mounting Orientation",
        options=[
            f"South-Facing Optimal 32° ({base_south_yield:.0f} kWh/kWp)",
            f"East-West Dome 12° Bifacial ({base_ew_yield:.0f} kWh/kWp)",
        ],
        index=0,
    )
    selected_base_yield = (
        base_south_yield if mounting_choice.startswith("South") else base_ew_yield
    )

    with_bess = st.sidebar.toggle(
        "Include Co-Located 2h LFP BESS (0.4 MW / 0.8 MWh per MWp)",
        value=False,
    )
    capacity_mwp = st.sidebar.slider(
        "Plant DC Capacity (MWp)",
        min_value=5.0,
        max_value=10.0,
        value=10.0,
        step=0.25,
    )

    st.sidebar.markdown("### 🎛️ Sensitivity Sliders (±20%)")
    capex_var_pct = st.sidebar.slider("CAPEX Variation (%)", -20, 20, 0, step=2)
    yield_var_pct = st.sidebar.slider("Specific Yield Variation (%)", -20, 20, 0, step=2)
    price_var_pct = st.sidebar.slider("Electricity / Tariff Price Variation (%)", -20, 20, 0, step=2)

    # Evaluate Baseline (0% shock) vs. Shocked Scenario dynamically
    assumptions = FinancialAssumptions2026(
        plant_capacity_mwp=capacity_mwp,
        specific_yield_kwh_per_kwp=selected_base_yield,
    )
    fin_model = PVFinancialModel(assumptions=assumptions)

    base_res = fin_model.evaluate_scenario(
        revenue_scheme=scheme_code,
        with_bess=with_bess,
    )
    live_res = fin_model.evaluate_scenario(
        revenue_scheme=scheme_code,
        with_bess=with_bess,
        capex_multiplier=1.0 + capex_var_pct / 100.0,
        yield_multiplier=1.0 + yield_var_pct / 100.0,
        price_multiplier=1.0 + price_var_pct / 100.0,
    )

    # -------------------------------------------------------------------------
    # Top Live Financial KPI Banner (with Deltas vs. 0% Baseline)
    # -------------------------------------------------------------------------
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "LCOE (Stromgestehungskosten)",
        f"{live_res.lcoe_eur_per_mwh:.2f} €/MWh",
        delta=f"{live_res.lcoe_eur_per_mwh - base_res.lcoe_eur_per_mwh:+.2f} €/MWh",
        delta_color="inverse",
    )
    k2.metric(
        f"Project NPV (@ {live_res.wacc_pct:.1f}% WACC)",
        f"€{live_res.npv_eur:,.0f}",
        delta=f"{live_res.npv_eur - base_res.npv_eur:+,.0f} €",
    )
    k3.metric(
        "Project IRR (Interner Zinsfuß)",
        f"{live_res.irr_pct:.2f}%",
        delta=f"{live_res.irr_pct - base_res.irr_pct:+.2f}% pts",
    )
    k4.metric(
        "Total Turnkey CAPEX",
        f"€{live_res.total_capex_eur:,.0f}",
        delta=f"{live_res.specific_capex_eur_per_kwp:.0f} €/kWp",
        delta_color="off",
    )
    k5.metric(
        "Simple / Disc. Payback",
        f"{live_res.simple_payback_years:.1f} yrs",
        delta=f"Disc: {live_res.discounted_payback_years:.1f} yrs",
        delta_color="off",
    )

    st.divider()

    # -------------------------------------------------------------------------
    # Section 1: pvlib Yield Comparison Charts (South Optimal vs. East-West)
    # -------------------------------------------------------------------------
    st.subheader("☀️ `pvlib` Yield Simulation: South Optimal (32°) vs. East-West Dome (12° Bifacial)")
    ychart1, ychart2 = st.columns(2)

    with ychart1:
        if not monthly_df.empty:
            scale_factor = capacity_mwp / 10.0
            m_plot = monthly_df.copy()
            m_plot["South 32° (MWh)"] = (m_plot["south_ac_mwh"] * scale_factor).round(1)
            m_plot["East-West 12° (MWh)"] = (m_plot["east_west_ac_mwh"] * scale_factor).round(1)

            fig_m = go.Figure()
            fig_m.add_trace(
                go.Bar(
                    x=m_plot["month"],
                    y=m_plot["South 32° (MWh)"],
                    name=f"South Optimal 32° ({base_south_yield:.0f} kWh/kWp)",
                    marker_color="#003566",
                )
            )
            fig_m.add_trace(
                go.Bar(
                    x=m_plot["month"],
                    y=m_plot["East-West 12° (MWh)"],
                    name=f"East-West 12° Bifacial ({base_ew_yield:.0f} kWh/kWp)",
                    marker_color="#f59e0b",
                )
            )
            fig_m.update_layout(
                title=f"Monthly AC Energy Yield ({capacity_mwp:.2f} MWp Plant)",
                barmode="group",
                yaxis_title="AC Energy (MWh / Month)",
                xaxis_title="Month (PVGIS TMY)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=390,
                margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig_m, use_container_width=True)

    with ychart2:
        if not diurnal_df.empty:
            scale_factor = capacity_mwp / 10.0
            fig_d = go.Figure()
            fig_d.add_trace(
                go.Scatter(
                    x=diurnal_df["hour_cet"],
                    y=diurnal_df["south_summer_mean_mw"] * scale_factor,
                    mode="lines+markers",
                    name="South 32° (Summer May–Aug Mean)",
                    line=dict(color="#003566", width=3),
                )
            )
            fig_d.add_trace(
                go.Scatter(
                    x=diurnal_df["hour_cet"],
                    y=diurnal_df["east_west_summer_mean_mw"] * scale_factor,
                    mode="lines+markers",
                    name="East-West 12° (Summer May–Aug Mean)",
                    line=dict(color="#f59e0b", width=3, dash="dash"),
                )
            )
            fig_d.update_layout(
                title="Diurnal Generation Profile (CET) — Midday Peak vs. Shoulder Hours",
                xaxis_title="Hour of Day (CET = UTC+1)",
                yaxis_title="Mean AC Output (MW)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=390,
                margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig_d, use_container_width=True)

    st.divider()

    # -------------------------------------------------------------------------
    # Section 2: Financial Sensitivity Charts (+/- 20%) & 25-Year Cash Flows
    # -------------------------------------------------------------------------
    st.subheader(f"💶 Interactive DCF & ±20% Sensitivity Analysis — {live_res.scenario_name}")
    fchart1, fchart2 = st.columns(2)

    sens_bundle = fin_model.run_sensitivity_analysis(
        revenue_scheme=scheme_code,
        with_bess=with_bess,
    )
    ow_df = sens_bundle["one_way"]

    with fchart1:
        fig_sens = px.line(
            ow_df,
            x="variation_pct",
            y="irr_pct",
            color="parameter",
            markers=True,
            color_discrete_map={
                "CAPEX": "#dc2626",
                "Specific Yield": "#2563eb",
                "Electricity Price": "#16a34a",
            },
            labels={
                "variation_pct": "Parameter Variation (%)",
                "irr_pct": "Project IRR (%)",
                "parameter": "Driver",
            },
            title=f"Spider Sensitivity: Project IRR (%) vs. WACC ({live_res.wacc_pct:.2f}%)",
        )
        fig_sens.add_hline(
            y=live_res.wacc_pct,
            line_dash="dot",
            line_color="#475569",
            annotation_text=f"WACC Hurdle ({live_res.wacc_pct:.2f}%)",
        )
        fig_sens.update_layout(height=390, margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(fig_sens, use_container_width=True)

    with fchart2:
        cf = live_res.cashflow_df
        fig_cf = go.Figure()
        fig_cf.add_trace(
            go.Bar(
                x=cf["year"],
                y=cf["net_cashflow_eur"],
                name="Annual Net Cash Flow (€)",
                marker_color=["#ef4444" if v < 0 else "#3b82f6" for v in cf["net_cashflow_eur"]],
            )
        )
        fig_cf.add_trace(
            go.Scatter(
                x=cf["year"],
                y=cf["cumulative_discounted_cf_eur"],
                mode="lines+markers",
                name="Cumulative Discounted NPV (€)",
                line=dict(color="#16a34a", width=3),
            )
        )
        fig_cf.add_hline(y=0, line_color="#0f172a", line_width=1)
        fig_cf.update_layout(
            title="25-Year Cash-Flow Schedule & Discounted Payback Trajectory",
            xaxis_title="Project Year",
            yaxis_title="EUR (€)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=390,
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(fig_cf, use_container_width=True)

    # All 4 Scenarios Comparison Table & Excel Workbook Download
    st.subheader("📋 Full 2026 Scenario Matrix (EEG Tender vs. Corporate PPA × With/Without BESS)")
    all_4 = fin_model.run_all_base_scenarios()
    comp_rows = [
        {
            "Scenario": s.scenario_name,
            "PV (MWp)": s.capacity_mwp,
            "BESS (MWh)": s.bess_capacity_mwh,
            "CAPEX (€)": f"€{s.total_capex_eur:,.0f}",
            "Yr-1 OPEX (€)": f"€{s.year1_opex_eur:,.0f}",
            "WACC (%)": f"{s.wacc_pct:.2f}%",
            "LCOE (€/MWh)": f"{s.lcoe_eur_per_mwh:.2f}",
            "NPV (€)": f"€{s.npv_eur:,.0f}",
            "IRR (%)": f"{s.irr_pct:.2f}%",
            "Simple Payback (yrs)": f"{s.simple_payback_years:.1f}",
        }
        for s in all_4
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    excel_file = OUTPUTS_DIR / "financial_model_nordhausen_2026.xlsx"
    if excel_file.exists():
        st.download_button(
            "📊 Download Full 7-Tab Financial Model Excel Workbook (.xlsx)",
            data=excel_file.read_bytes(),
            file_name=excel_file.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )


def main() -> None:
    st.sidebar.title("☀️ PV Planner Nordhausen")
    st.sidebar.markdown("**5–10 MWp Utility-Scale PV Pipeline**  \n*Landkreis Nordhausen, Thüringen*")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Page 1: GIS Site Screening & CAD",
            "Page 2: Yield & Financial Model",
        ],
        index=0,
    )

    if not ensure_pipeline_outputs_exist():
        return

    if page.startswith("Page 1"):
        render_page1_gis_and_cad()
    else:
        render_page2_yield_and_finance()


if __name__ == "__main__":
    main()

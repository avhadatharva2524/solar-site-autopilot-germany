# ☀️ Solar Site Autopilot — Germany (5–10 MWp Utility-Scale PV Pipeline)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/GIS-EPSG%3A25832%20%7C%20GeoPandas-2D6A4F?style=for-the-badge" alt="GIS EPSG:25832"/>
  <img src="https://img.shields.io/badge/AutoCAD-ezdxf%20R2018-C1121F?style=for-the-badge" alt="ezdxf AutoCAD"/>
  <img src="https://img.shields.io/badge/Solar%20Yield-pvlib%20%2B%20PVGIS-F59E0B?style=for-the-badge" alt="pvlib PVGIS"/>
  <img src="https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Folium-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Tests-11%20Passed-16A34A?style=for-the-badge" alt="Tests Passed"/>
</p>

> **From raw German open geodata to ready-to-plot AutoCAD DXF drawings, 20 kV grid cable sizing, `pvlib` energy yields, 2026 financial models, and an interactive Streamlit dashboard — fully automated in Python.**

---

## 📖 Project Overview (In Simple Words)

Building a utility-scale solar farm in Germany normally takes months of manual work across separate GIS, CAD, electrical engineering, and financial teams. **Solar Site Autopilot — Germany** automates this entire 5–10 MWp project development lifecycle in one modular, end-to-end Python pipeline, demonstrated on **Landkreis Nordhausen (Thuringia)**.

First, the pipeline connects directly to official German open-data portals (**Geoportal Thüringen**, **TLLLR agricultural field blocks**, **TLUBN conservation zones**) and **OpenStreetMap** to download terrain, settlements, forests, water bodies, protected habitats, highways, railways, and high-voltage substations. Every dataset is standardized into Germany's official metric coordinate system (**ETRS89 / UTM Zone 32N — EPSG:25832**) with built-in offline fallbacks so the workflow never breaks.

Next, an automated GIS screening engine filters out restricted land—including a **500-meter buffer around towns** (*LEP Thüringen*), forests, water bodies, Natura 2000/NSG/LSG protected zones, and **slopes steeper than 15%** that cause soil erosion or exceed pile-driving machine limits. The remaining buildable plots are scored and ranked based on size (`> 5 ha`), south-facing orientation, proximity to the **A38 motorway or railways (`< 2 km`)**, and distance to the nearest **110/20 kV substation (`< 3 km`)**.

For the #1 ranked site (`NDH_PV_381`, `7.87 ha`, just `20 m` from the A38 and `1.66 km` from `UW Nordhausen`), the software automatically generates two **AutoCAD R2018 DXF** drawings: a clean, title-block-free **site layout** spaced to avoid winter-solstice shading (`Dec 21`), and an **electrical Single-Line Diagram (SLD)** that calculates the exact `20 kV` underground cable cross-section (`240 mm² Al`).

Finally, the pipeline simulates annual electricity production using **EU JRC PVGIS** weather data and **`pvlib`** (comparing South-facing vs. East-West designs), evaluates 25-year **CAPEX, OPEX, LCOE, NPV, and IRR** across **EEG Tenders vs. Corporate PPAs** (with and without a **2-hour LFP Battery Storage System**), exports a formatted 7-tab **Excel financial workbook** and **2-page German Investment Committee PDF**, and visualizes everything in an interactive **Streamlit** web app.

---

## 🖼️ Interactive Dashboard & Output Gallery

### 1. Interactive GIS Site Screening, Exclusion Zones & Top 5 MCDA Ranking
*Explore toggleable hard exclusions (500 m LEP settlement buffers, forests, TLUBN protected areas, >15% slopes), BAB A38 / railway corridors, 110/20 kV substations, and interactive popups for the Top 5 ranked solar plots.*

![Interactive GIS Site Screening Map](docs/screenshots/01_gis_site_screening_map.jpg)

---

### 2. Automated AutoCAD Site Layout (Title-Block-Free) & 20 kV Electrical SLD
*Shading-free `2P` bifacial module rows calculated for Dec 21 winter solstice (`10.58 m` pitch at `51.5°N`), perimeter fence, gravel access roads, 15× 330 kVA inverters, 20 kV transformer station, and IEC Single-Line Diagram with VDE-AR-N 4110 voltage-drop cable sizing (`240 mm² Al`, `ΔU = 0.89%`).*

![Automated AutoCAD Layout and Electrical SLD](docs/screenshots/02_autocad_layout_and_sld.jpg)

---

### 3. `pvlib` Solar Yield Simulation (South Optimal 32° vs. East-West 12° Bifacial)
*Powered by live EU JRC PVGIS Typical Meteorological Year (TMY) data (`GHI = 1,119.4 kWh/m²/yr`), comparing monthly generation and 24-hour CET diurnal curves (`1,145 kWh/kWp` South vs. `917 kWh/kWp` East-West).*

![pvlib Yield Comparison and KPIs](docs/screenshots/03_pvlib_yield_and_kpis.jpg)

---

### 4. Real-Time 2026 Financial Sensitivity Analysis & Scenario Matrix (EEG vs. PPA × BESS)
*Interactive `±20%` sensitivity sliders for CAPEX, specific yield, and electricity prices, spider IRR vs. WACC hurdle chart, 25-year cumulative NPV trajectory, and one-click 7-tab Excel download.*

![Interactive DCF Sensitivity Analysis and Scenario Matrix](docs/screenshots/04_dcf_sensitivity_and_scenarios.jpg)

---

## 📊 Key Results Snapshot — Landkreis Nordhausen (`10.0 MWp` Reference)

| Module | Key Engineering / Financial Deliverable | Verified Result |
| :--- | :--- | :--- |
| **Phase 1 — GIS Ingestion** | Live GDI-Th WFS 2.0.0 (`ATKIS`, `TLLLR DFK`, `TLUBN`) + OSM Overpass | `1,399` real field blocks (`20,079 ha`) in `EPSG:25832` |
| **Phase 2 — Site Screening** | Hard exclusions (`58.6%` removed) → MCDA Top 5 Ranking | **#1 `NDH_PV_381`**: `7.87 ha`, `1.1%` slope, `1.66 km` to `UW Nordhausen`, `20 m` to `A38` (**93.0/100**) |
| **Phase 3 — CAD & SLD** | AutoCAD R2018 DXFs (`site_1_layout_nordhausen.dxf` & `sld.dxf`) | `173` tables (`5.35 MWp` physical South layout), `10.58 m` pitch, **`240 mm² Al`** 20 kV cable (`ΔU = 0.89%`) |
| **Phase 4 — Yield (`pvlib`)** | Live EU JRC PVGIS TMY (`GHI = 1,119.4 kWh/m²/yr`) | **South 32°**: `1,145.4 kWh/kWp` (`PR 85.7%`) vs. **East-West 12°**: `916.9 kWh/kWp` (`41.3%` shoulder) |
| **Phase 4 — Finance (2026)** | 25-yr DCF (`635 €/kWp` PV, `210 €/kWh` BESS, `±20%` sensitivity) | **EEG PV**: `IRR 5.94%` (`+€443k`) \| **EEG+BESS**: `IRR 6.42%` (`+€908k`) \| **PPA PV**: `IRR 7.34%` (`+€835k`) |
| **Phase 5 — UI & Docs** | Streamlit 2-Page App + 2-Page German IC Summary | [`docs/Projektzusammenfassung_DE.pdf`](docs/Projektzusammenfassung_DE.pdf) & [`docs/Projektzusammenfassung_DE.md`](docs/Projektzusammenfassung_DE.md) |

---

## 🏗️ Repository Structure

```text
solar-site-autopilot-germany/
├── app/
│   └── app.py                        # Two-page interactive Streamlit dashboard (Folium GIS + Plotly DCF)
├── data/
│   └── processed/                    # Validated EPSG:25832 GeoJSONs, 25m DGM GeoTIFF & cached PVGIS TMY CSV
├── docs/
│   ├── screenshots/                  # Streamlit dashboard UI screenshots
│   ├── Projektzusammenfassung_DE.md  # 2-Page German Investment Committee Summary (Markdown)
│   └── Projektzusammenfassung_DE.pdf # 2-Page German Investment Committee Dossier (Print-ready A4 PDF)
├── outputs/
│   ├── top5_pv_sites_nordhausen.geojson
│   ├── phase2_top5_screening_map.png
│   ├── site_1_layout_nordhausen.dxf          # Title-block-free AutoCAD R2018 site layout (EPSG:25832)
│   ├── site_1_electrical_sld_nordhausen.dxf  # 20 kV Electrical Single-Line Diagram (IEC / VDE-AR-N 4110)
│   ├── yield_comparison_monthly_nordhausen.csv
│   └── financial_model_nordhausen_2026.xlsx  # Formatted 7-tab Investment Committee Excel workbook
├── src/
│   ├── config.py                     # CRS (EPSG:25832), API endpoints, MCDA weights & regulatory constants
│   ├── gis/                          # WFS/Overpass ingestion, terrain slope/aspect, MCDA screening & maps
│   ├── cad/                          # Winter-solstice pitch math, ezdxf site layout & 20 kV cable SLD
│   ├── energy/                       # PVGIS TMY weather client & pvlib South vs. East-West simulator
│   ├── finance/                      # 2026 German DCF model (EEG/PPA/BESS), sensitivity & openpyxl exporter
│   └── docs_pdf_generator.py         # Automated 2-page A4 German PDF generator
├── tests/                            # 11 automated pytest unit, DXF audit & Streamlit AppTest checks
├── main.py                           # Master CLI pipeline orchestrator
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/avhadatharva2524/solar-site-autopilot-germany.git
cd solar-site-autopilot-germany

# 2. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run the end-to-end pipeline (live APIs or fast cached/offline modes)
python main.py --use-cached   # Fast ~4s run using cached EPSG:25832 & PVGIS TMY data
# python main.py              # Fresh live pull from Geoportal Thüringen WFS, OSM Overpass & PVGIS
# python main.py --offline    # 100% offline run using georeferenced synthetic fallbacks

# 4. Run automated verification suite (Phases 1–5)
pytest tests/ -v

# 5. Launch the interactive Streamlit web dashboard
streamlit run app/app.py
```

---

## 📄 License

MIT License — built for utility-scale solar engineering, GIS automation, and renewable energy project development in Germany.

"""
Phase 5.2: Two-Page A4 German Investment-Committee PDF Dossier Generator.
Erzeugt die zweiseitige deutsche Projektzusammenfassung (`docs/Projektzusammenfassung_DE.pdf`)
im Layout einer professionellen Investitionsausschuss-Vorlage (IC-Memo).
"""

from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_pv_planner")

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from src.config import DOCS_DIR, OUTPUTS_DIR


def _draw_wrapped_paragraph(
    ax,
    x: float,
    y: float,
    title: str,
    paragraphs: list[str],
    width_chars: int = 106,
    line_step: float = 0.0155,
) -> float:
    """Render a section heading and wrapped German body text on normalized [0..1] A4 coordinates."""
    ax.text(x, y, title, fontsize=9.4, fontweight="bold", color="#003566", va="top")
    cursor_y = y - 0.020
    for para in paragraphs:
        wrapped = textwrap.fill(para, width=width_chars)
        n_lines = wrapped.count("\n") + 1
        ax.text(
            x,
            cursor_y,
            wrapped,
            fontsize=8.35,
            color="#1e293b",
            va="top",
            linespacing=1.32,
        )
        cursor_y -= n_lines * line_step + 0.008
    return cursor_y


def generate_german_executive_pdf(
    pdf_path: Path | None = None,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Render a strictly 2-page A4 German Investment-Committee PDF summary."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    target_pdf = pdf_path or (DOCS_DIR / "Projektzusammenfassung_DE.pdf")

    with PdfPages(target_pdf) as pdf:
        # =====================================================================
        # PAGE 1: Methodik, GIS-Weißflächenanalyse & Standort #1 (NDH_PV_381)
        # =====================================================================
        fig1 = plt.figure(figsize=(8.27, 11.69), dpi=200, facecolor="#ffffff")
        ax1 = fig1.add_axes([0, 0, 1, 1])
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis("off")

        # Top Navy Header Banner
        ax1.add_patch(mpatches.Rectangle((0.05, 0.905), 0.90, 0.062, fc="#003566", ec="none"))
        ax1.text(
            0.068,
            0.946,
            "INVESTITIONSAUSSCHUSS-VORLAGE (IC-MEMO) — FREIFLÄCHEN-PV LANDKREIS NORDHAUSEN",
            fontsize=9.4,
            fontweight="bold",
            color="#ffffff",
            va="center",
        )
        ax1.text(
            0.068,
            0.920,
            "Automatisierte Standortidentifikation, CAD-/20-kV-Auslegung & 2026 DCF-Wirtschaftlichkeit (5–10 MWp | EPSG:25832)",
            fontsize=7.8,
            color="#ffd60a",
            va="center",
        )

        cy = 0.885
        cy = _draw_wrapped_paragraph(
            ax1,
            0.055,
            cy,
            "1. Projektziel, Open-Data-Architektur & Koordinatenreferenzsystem (EPSG:25832)",
            [
                "Gegenstand dieser Vorlage ist die vollautomatisierte Projektentwicklung einer 5–10 MWp Freiflächen-Photovoltaikanlage "
                "(FF-PV) im Landkreis Nordhausen (Thüringen). Sämtliche Geodaten wurden primär über amtliche OGC-WFS-2.0.0-Dienste "
                "der GDI Thüringen (TLBG ATKIS Basis-DLM, TLLLR Digitale Feldblockkarte agrar:DFK_VIEW_F mit 1.399 Schlägen, TLUBN "
                "Schutzgebiete) sowie die OpenStreetMap Overpass API bezogen und strikt in das amtliche metrische System ETRS89 / UTM "
                "Zone 32N (EPSG:25832) überführt. Im Gegensatz zu Web-Mercator (EPSG:3857, Flächenverzerrung Faktor 2,58 auf 51,5° N) "
                "sichert EPSG:25832 rechtssichere Abstandspuffer, exakte Hektarflächen und physikalisch korrekte DGM-Gradienten."
            ],
        )

        cy = _draw_wrapped_paragraph(
            ax1,
            0.055,
            cy - 0.004,
            "2. GIS-Weißflächenanalyse: Fachliche & Raumordnerische Begründung der Ausschlusskriterien",
            [
                "• 500 m Siedlungsabstand (LEP Thüringen 2025 & Regionalplan Nordthüringen): Da FF-PV außerhalb des privilegierten "
                "200-m-Fernverkehrsstreifens (§ 35 Abs. 1 Nr. 8b BauGB) einer kommunalen Bauleitplanung (§ 12 BauGB vorhabenbezogener "
                "B-Plan) bedarf, ist der Gemeinderatsbeschluss der kritische Pfad. Der 500-m-Puffer zu Ortslagen (AX_Ortslage) verhindert "
                "optische Bedrängung, Umzingelungswirkung und Blendung und sichert die kommunale Akzeptanz.",
                "• Maximale Hangneigung 15 % (DGM-Gradientenanalyse via rasterio & numpy): Oberhalb von 15 % (~8,53°) erreichen "
                "hydraulische Rammgeräte (z. B. Gayk HRE) ihre Kipp- und Traktionsgrenze, sodass Gründungs- und Erdbaukosten eskalieren. "
                "Zudem droht auf den schluffigen Löss- und Buntsandsteinböden Nordhausens durch gebündelten Traufkantenabfluss bei "
                "Starkregen massive Rillenerosion (Genehmigungshemmnis der Unteren Wasser- und Bodenschutzbehörde).",
                "• Ökologische Hartausschlüsse (58,6 % Flächenreduktion): Ausschluss aller Waldflächen (1.214 Polygone, ThürWaldG), "
                "Gewässer (80 Polygone, § 38 WHG) sowie der 26 TLUBN-Schutzgebiete (Natura 2000 FFH/SPA, NSG § 23, LSG § 26 BNatSchG). "
                "Aus 20.079 ha Brutto-Acker-/Grünland verbleiben 450 zusammenhängende Weißflächen (8.319 ha)."
            ],
        )

        cy = _draw_wrapped_paragraph(
            ax1,
            0.055,
            cy - 0.004,
            "3. Multikriterielle Standortbewertung (MCDA) & Favorit #1: NDH_PV_381 (93,00 / 100 Punkte)",
            [
                "Gewichtung der weichen Faktoren: Netznähe < 3 km zum 50-Hz-Umspannwerk 110/20 kV (35 %), zusammenhängende Fläche > 5 ha "
                "(25 %), Nähe < 2 km zu BAB A38 / Schiene (25 %) und Südexposition 135°–225° (15 %). Der erstplatzierte Standort "
                "NDH_PV_381 (7,87 ha, 1,1 % Südost-Neigung 158,6°) liegt nur 20 m nördlich der Autobahn A 38 (privilegiert nach § 35 Abs. 1 "
                "Nr. 8b BauGB UND förderfähig im 500-m-Korridor nach § 37 Abs. 1 Nr. 2c EEG) sowie 1,66 km vom UW Nordhausen (TEN) entfernt."
            ],
        )

        # Embed Phase 2 Static Screening Map Thumbnail on bottom half of Page 1
        map_png = outputs_dir / "phase2_top5_screening_map.png"
        if map_png.exists():
            ax_img1 = fig1.add_axes([0.07, 0.045, 0.86, max(0.28, cy - 0.065)])
            ax_img1.imshow(mpimg.imread(map_png))
            ax_img1.axis("off")

        ax1.text(0.50, 0.018, "Seite 1 von 2 — Projektzusammenfassung Freiflächen-PV Landkreis Nordhausen (Vertraulich / IC-Vorlage)", ha="center", fontsize=7.8, color="#64748b")
        pdf.savefig(fig1)
        plt.close(fig1)

        # =====================================================================
        # PAGE 2: CAD/20-kV-Auslegung, pvlib-Ertrag & Finanzmodell 2026
        # =====================================================================
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=200, facecolor="#ffffff")
        ax2 = fig2.add_axes([0, 0, 1, 1])
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis("off")

        ax2.add_patch(mpatches.Rectangle((0.05, 0.925), 0.90, 0.042, fc="#1d3557", ec="none"))
        ax2.text(
            0.068,
            0.946,
            "TECHNISCHE AUSLEGUNG (CAD & 20-kV-SLD), ERTRAGSSIMULATION & FINANZMODELL 2026",
            fontsize=9.2,
            fontweight="bold",
            color="#ffffff",
            va="center",
        )

        cy2 = 0.905
        cy2 = _draw_wrapped_paragraph(
            ax2,
            0.055,
            cy2,
            "4. Automatisierte AutoCAD-Planung (ezdxf) & 20-kV-Mittelspannungsauslegung (VDE-AR-N 4110)",
            [
                "• Verschattungsfreier Lageplan (site_1_layout_nordhausen.dxf, ohne Schriftfeld für direktes AutoCAD-Plotting): Auf Basis "
                "der Wintersonnenwende (21.12., 51,51° N -> Sonnenhöhe 15,05° am wahren Mittag) resultiert für 20°-geneigte 2P-Bifazialtische "
                "(620 Wp N-Type TOPCon, 28 Module/String @ 1.500 V DC) ein Reihenabstand von 10,58 m (GCR = 0,452). Auf beiden Teilfeldern "
                "von NDH_PV_381 werden 173 Tische (308 Strings = 8.624 Module = 5,35 MWp DC Süd; bis ~8,5 MWp Ost-West), 15× 330-kVA-"
                "Wechselrichter, 4,0-m-Schotterringwege (DIN 14090), Zaun (2,0 m Grenzabstand) und die 20-kV-Übergabestation platziert.",
                "• 20-kV-Kabelbemessung & SLD (site_1_electrical_sld_nordhausen.dxf): Für 10,0 MWp Anschlusskapazität am UW Nordhausen "
                "(U_n = 20 kV, cos φ = 0,95 -> I_max = 303,9 A, Trassenlänge L = 1.995 m inkl. 20 % Zuschlag) ergibt die komplexe Drehstrom-"
                "Spannungsfallformel ein Erdkabel (3×1×240 mm² Al/25) NA2XS(F)2Y 12/20 kV (Strombelastbarkeit I_z = 360 A >= 303,9 A nach "
                "DIN VDE 0276-620; Spannungsfall ΔU = 177,8 V = 0,89 % << 2,0 % VDE-AR-N 4110 Grenzwert)."
            ],
        )

        cy2 = _draw_wrapped_paragraph(
            ax2,
            0.055,
            cy2 - 0.003,
            "5. pvlib-Ertragssimulation (EU JRC PVGIS TMY Nordhausen: GHI = 1.119,4 kWh/m²/a)",
            [
                "• Süd-Aufständerung (32° Optimalneigung, DC/AC 1,12): 1.145,4 kWh/kWp/a (PR = 85,71 %, Randstundenanteil 37,8 %).",
                "• Ost-West-Aufständerung (12° A-Frame Bifazial, DC/AC 1,20): 916,9 kWh/kWp/a (PR = 82,64 %, Randstundenanteil 41,3 %). "
                "Trotz geringerem kWh/kWp-Wert ermöglicht Ost-West +45 % höhere Flächendichte (MWp/ha) und höhere Spot-Marktwertfaktoren."
            ],
        )

        cy2 = _draw_wrapped_paragraph(
            ax2,
            0.055,
            cy2 - 0.003,
            "6. Finanzmodell 2026: Herleitung von EEG-Höchstwerten, Corporate-PPA-Preisen & BESS-Effekt",
            [
                "• Kostenbasis 2026: Turnkey-PV-CAPEX 635 EUR/kWp (Marktkorridor 600–750 EUR/kWp); 2h-LFP-Speicher (4 MW / 8 MWh gemäß "
                "§ 39n EEG InnAusV >= 25 % Leistung) zu 210 EUR/kWh; PV-OPEX 12,50 EUR/kWp/a zzgl. 0,2 ct/kWh (§ 6 EEG Kommunalabgabe).",
                "• Herleitung EEG-Szenarien (WACC 5,20 % dank ~75–80 % KfW-270-Fremdkapital): Standard-FF-PV-Zuschlag 64,50 EUR/MWh "
                "(20 J., unter BNetzA-Höchstwert ~6,80 ct/kWh) leidet unter § 51 EEG (Solarpaket I: 0 EUR Marktprämie bei negativen Spot-"
                "preisen, ~6 % Mittagsverlust). Mit BESS qualifiziert das Projekt für die EEG-Innovationsausschreibung (77,50 EUR/MWh) und "
                "verschiebt negative Mittagsstunden in den Abendpeak -> NPV verdoppelt sich von +443 T€ auf +908 T€ (IRR 6,42 %).",
                "• Herleitung Corporate Green PPA (15 J. + 10 J. Merchant, WACC 5,90 %): Abgeleitet aus EEX Phelix-DE Base (~82 EUR/MWh) "
                "× Marktwertfaktor Solar (~0,75 bei >100 GWp PV-Kannibalisierung) + HKN (~3,5 EUR/MWh) abzgl. Strukturierung = 67,50 EUR/MWh "
                "(PV-Only, IRR 7,34 %) bzw. 78,50 EUR/MWh als Shaped Hybrid-PPA mit BESS (Profilfaktor ~0,92, NPV +845 T€, IRR 7,11 %)."
            ],
        )

        # Financial KPI Summary Table
        ax_tbl = fig2.add_axes([0.055, cy2 - 0.145, 0.89, 0.135])
        ax_tbl.axis("off")
        cols = ["Szenario (10,0 MWp Referenz, 25 J.)", "CAPEX", "OPEX J.1", "WACC", "LCOE", "NPV (€)", "IRR", "Payback"]
        rows = [
            ["1. EEG-Ausschreibung — PV Only", "6,35 Mio. €", "146,5 T€", "5,20 %", "60,98 €/MWh", "+443.119 €", "5,94 %", "12,3 J."],
            ["2. EEG-InnAusV (§ 39n) — PV + BESS", "8,03 Mio. €", "183,4 T€", "5,20 %", "73,92 €/MWh", "+907.659 €", "6,42 %", "11,5 J."],
            ["3. Corporate Green PPA — PV Only", "6,35 Mio. €", "146,5 T€", "5,90 %", "63,94 €/MWh", "+835.359 €", "7,34 %", "10,6 J."],
            ["4. Shaped Corporate PPA — PV + BESS", "8,03 Mio. €", "183,4 T€", "5,90 %", "77,51 €/MWh", "+845.327 €", "7,11 %", "10,5 J."],
        ]
        tbl = ax_tbl.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.7)
        tbl.auto_set_column_width(col=list(range(len(cols))))
        for (ri, ci), cell in tbl.get_celld().items():
            if ri == 0:
                cell.set_facecolor("#003566")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#eff6ff" if ri in (2, 4) else "#ffffff")
                if ci in (0, 5, 6):
                    cell.set_text_props(fontweight="bold")
            cell.set_edgecolor("#cbd5e1")

        # Embed CAD Layout + SLD Previews side-by-side above recommendation footer
        cad_png = outputs_dir / "phase3_site_1_layout_preview.png"
        sld_png = outputs_dir / "phase3_site_1_sld_preview.png"
        img_top = max(0.078, cy2 - 0.160)
        img_h = max(0.140, img_top - 0.078)
        if cad_png.exists():
            ax_c1 = fig2.add_axes([0.055, 0.074, 0.41, img_h])
            ax_c1.imshow(mpimg.imread(cad_png))
            ax_c1.axis("off")
        if sld_png.exists():
            ax_c2 = fig2.add_axes([0.485, 0.074, 0.46, img_h])
            ax_c2.imshow(mpimg.imread(sld_png))
            ax_c2.axis("off")

        rec_text = textwrap.fill(
            "IC-Beschlussempfehlung: Pachtsicherung Standort #1 (NDH_PV_381, A38-Privilegierung nach § 35 BauGB), "
            "Netzreservierung 10 MWp am UW Nordhausen & Gebotsvorbereitung EEG-Innovationsausschreibung (§ 39n EEG) "
            "mit Option auf ein 15-jähriges Shaped Corporate PPA.",
            width=112,
        )
        ax2.text(
            0.055,
            0.062,
            rec_text,
            fontsize=7.5,
            fontweight="bold",
            color="#003566",
            va="top",
            linespacing=1.22,
        )
        ax2.text(0.50, 0.013, "Seite 2 von 2 — Projektzusammenfassung Freiflächen-PV Landkreis Nordhausen (Vertraulich / IC-Vorlage)", ha="center", fontsize=7.8, color="#64748b")
        pdf.savefig(fig2)
        plt.close(fig2)

    return target_pdf


if __name__ == "__main__":
    out = generate_german_executive_pdf()
    print(f"Generated 2-page German IC PDF -> {out}")

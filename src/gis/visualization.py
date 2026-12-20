"""
Phase 2.3: Publication-Grade Static Cartographic Map Renderer (`matplotlib` + `geopandas`).
Phase 2.3: Kartografische Visualisierung der Weißflächenanalyse & Top-5-PV-Potenzialflächen.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_pv_planner")

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")  # Headless rendering safe for CLI, pytest, and Streamlit server threads
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import numpy as np

from src.config import OUTPUTS_DIR, TARGET_CRS
from src.gis.data_ingestion import Phase1DataBundle
from src.gis.terrain_analysis import TerrainAnalyzer

logger = logging.getLogger(__name__)


class ScreeningMapRenderer:
    """
    Renders a high-resolution (250 DPI) engineering & investment-committee map in EPSG:25832
    showing DGM hillshade, all 5 hard exclusion constraints, grid/transport infrastructure,
    remaining buildable Weißflächen, and the Top 5 ranked PV sites with a summary scorecard.
    """

    def __init__(self, outputs_dir: Path = OUTPUTS_DIR) -> None:
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def render_screening_map(
        self,
        bundle: Phase1DataBundle,
        terrain: TerrainAnalyzer,
        exclusion_zones: gpd.GeoDataFrame,
        all_ranked_sites: gpd.GeoDataFrame,
        top5_sites: gpd.GeoDataFrame,
        filename: str = "phase2_top5_screening_map.png",
    ) -> Path:
        out_path = self.outputs_dir / filename

        g = terrain.grids
        t = g.transform
        nrows, ncols = g.elevation_m.shape
        min_x = float(t.c)
        max_y = float(t.f)
        max_x = min_x + ncols * float(t.a)
        min_y = max_y + nrows * float(t.e)
        extent = (min_x, max_x, min_y, max_y)

        fig = plt.figure(figsize=(16, 13.5), dpi=250, facecolor="#f8f9fa")
        gs = fig.add_gridspec(2, 1, height_ratios=[3.8, 1.15], hspace=0.14)
        ax = fig.add_subplot(gs[0])
        ax_tbl = fig.add_subplot(gs[1])

        # 1. Analytical DGM Hillshade & Hypsometric Relief Backdrop
        ls = LightSource(azdeg=315, altdeg=42)
        rgb_hillshade = ls.shade(
            g.elevation_m,
            cmap=plt.cm.terrain,
            dx=g.res_x_m,
            dy=g.res_y_m,
            vert_exag=2.2,
            blend_mode="soft",
        )
        ax.imshow(rgb_hillshade, extent=extent, origin="upper", alpha=0.42, zorder=1)

        # 2. Hard Exclusion Overlays (semi-transparent cartographic hierarchy)
        def _plot_excl(cid: str, facecolor: str, edgecolor: str, alpha: float, hatch: str = "") -> None:
            sub = exclusion_zones[exclusion_zones["constraint_id"] == cid]
            if not sub.empty:
                sub.plot(
                    ax=ax,
                    facecolor=facecolor,
                    edgecolor=edgecolor,
                    linewidth=0.5,
                    alpha=alpha,
                    hatch=hatch,
                    zorder=2,
                )

        _plot_excl("EXCL_FOREST", "#2d6a4f", "#1b4332", 0.34)
        _plot_excl("EXCL_SLOPE_GT15", "#bc6c25", "#9c6644", 0.34, hatch="..")
        _plot_excl("EXCL_PROTECTED_TLUBN", "#7209b7", "#560bad", 0.24, hatch="///")
        _plot_excl("EXCL_SETTLEMENT_500M", "#e63946", "#d62828", 0.22)
        _plot_excl("EXCL_WATER", "#0096c7", "#0077b6", 0.65)

        # Plot actual settlement urban cores darker inside the 500m buffer
        if not bundle.settlements.empty:
            bundle.settlements.plot(
                ax=ax, facecolor="#9d0208", edgecolor="#6a040f", linewidth=0.4, alpha=0.45, zorder=3
            )

        # 3. Remaining Eligible PV Candidate Plots ("Weißflächen")
        if not all_ranked_sites.empty:
            all_ranked_sites.plot(
                ax=ax,
                facecolor="#80ed99",
                edgecolor="#2b9348",
                linewidth=0.45,
                alpha=0.55,
                zorder=4,
            )

        # 4. Transport & Electrical Grid Infrastructure
        if not bundle.power_lines.empty:
            bundle.power_lines.plot(
                ax=ax, color="#ffb703", linewidth=1.3, linestyle="-.", alpha=0.9, zorder=5
            )
        if not bundle.railways.empty:
            bundle.railways.plot(
                ax=ax, color="#212529", linewidth=1.4, linestyle=(0, (4, 2)), alpha=0.85, zorder=5
            )
        if not bundle.motorway_a38.empty:
            bundle.motorway_a38.plot(ax=ax, color="#1d3557", linewidth=3.8, alpha=0.9, zorder=6)
            bundle.motorway_a38.plot(ax=ax, color="#fb8500", linewidth=2.2, alpha=0.95, zorder=6)

        if not bundle.substations.empty:
            sub_pts = bundle.substations.geometry.centroid
            ax.scatter(
                sub_pts.x,
                sub_pts.y,
                s=150,
                marker="D",
                facecolor="#00f5d4",
                edgecolor="#001219",
                linewidth=1.6,
                zorder=9,
            )
            for s_idx, (_, srow) in enumerate(bundle.substations.iterrows()):
                pt = srow.geometry.centroid
                s_dx = 8 if s_idx % 2 == 0 else -110
                s_dy = -14 if s_idx % 3 != 0 else 10
                ax.annotate(
                    str(srow["name"])[:24],
                    xy=(pt.x, pt.y),
                    xytext=(s_dx, s_dy),
                    textcoords="offset points",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#001219",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#e0fbfc", ec="#001219", alpha=0.88, lw=0.7),
                    zorder=10,
                )

        # 5. Highlight Top 5 Ranked PV Sites with Callout Badges
        if not top5_sites.empty:
            top5_sites.plot(
                ax=ax,
                facecolor="#ffd60a",
                edgecolor="#000814",
                linewidth=2.0,
                alpha=0.95,
                zorder=8,
            )
            offsets = [(24, 24), (-78, 22), (28, -26), (-82, -24), (26, 36)]
            for idx, row in top5_sites.iterrows():
                c = row.geometry.representative_point()
                dx_pt, dy_pt = offsets[idx % len(offsets)]
                ax.annotate(
                    f"#{int(row['rank'])} ({row['composite_score']:.1f})",
                    xy=(c.x, c.y),
                    xytext=(dx_pt, dy_pt),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#ffffff",
                    bbox=dict(boxstyle="round,pad=0.28", fc="#003566", ec="#ffd60a", lw=1.4),
                    arrowprops=dict(arrowstyle="-|>", color="#003566", lw=1.2),
                    zorder=11,
                )

        # Map frame, metric UTM km ticks, North arrow & Scale bar
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f} km E"))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f} km N"))
        ax.grid(True, linestyle=":", linewidth=0.5, color="#495057", alpha=0.45, zorder=7)
        ax.set_title(
            "Landkreis Nordhausen (Thüringen) — Automated 5–10 MWp PV Site Screening & Top 5 MCDA Ranking\n"
            f"Coordinate System: {TARGET_CRS} (ETRS89 / UTM Zone 32N) | "
            f"Eligible Plots: {len(all_ranked_sites)} Weißflächen",
            fontsize=12.5,
            fontweight="bold",
            pad=12,
            color="#0b132b",
        )

        # Scale bar (2 km) in bottom-left corner
        sb_x0 = min_x + 900.0
        sb_y0 = min_y + 750.0
        ax.plot([sb_x0, sb_x0 + 2000.0], [sb_y0, sb_y0], color="#000814", lw=4.0, zorder=12)
        ax.text(
            sb_x0 + 1000.0,
            sb_y0 + 220.0,
            "2.0 km",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.8),
            zorder=12,
        )

        # North arrow in top-left corner
        na_x = min_x + 950.0
        na_y = max_y - 1300.0
        ax.annotate(
            "N",
            xy=(na_x, na_y + 700.0),
            xytext=(na_x, na_y),
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", lw=2.0, color="#000814"),
            bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="#000814", lw=1.0),
            zorder=12,
        )

        # Legend
        legend_handles = [
            mpatches.Patch(facecolor="#e63946", alpha=0.35, edgecolor="#d62828", label="Settlements + 500 m Buffer (LEP TH)"),
            mpatches.Patch(facecolor="#2d6a4f", alpha=0.45, edgecolor="#1b4332", label="Forests (ThürWaldG)"),
            mpatches.Patch(facecolor="#7209b7", alpha=0.32, hatch="///", edgecolor="#560bad", label="TLUBN Protected (Natura 2000 / NSG / LSG)"),
            mpatches.Patch(facecolor="#bc6c25", alpha=0.42, hatch="..", edgecolor="#9c6644", label="Steep Terrain Slopes (> 15%)"),
            mpatches.Patch(facecolor="#0096c7", alpha=0.70, edgecolor="#0077b6", label="Water Bodies (WHG)"),
            mpatches.Patch(facecolor="#80ed99", alpha=0.70, edgecolor="#2b9348", label="Eligible PV Plots (Weißflächen)"),
            mpatches.Patch(facecolor="#ffd60a", alpha=0.95, edgecolor="#000814", lw=1.6, label="Top 5 Ranked PV Sites (5–10 MWp)"),
            Line2D([0], [0], color="#fb8500", lw=2.8, label="Autobahn A 38 Corridor"),
            Line2D([0], [0], color="#212529", lw=1.5, ls="--", label="Railway Network (DB)"),
            Line2D([0], [0], color="#ffb703", lw=1.5, ls="-.", label="HV/MV Power Lines"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="#00f5d4", markeredgecolor="#001219", markersize=8, label="MV/HV Substation (UW)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="upper right",
            fontsize=7.8,
            framealpha=0.92,
            facecolor="white",
            edgecolor="#adb5bd",
            ncol=2,
        )

        # 6. Bottom Panel: Top 5 Executive Scorecard Table
        ax_tbl.axis("off")
        col_labels = [
            "Rank",
            "Plot ID",
            "TLLLR FLIK ID",
            "Net Area (ha)",
            "Target MWp",
            "Mean Slope",
            "Aspect (°)",
            "Dist. UW (km)",
            "Dist. A38/Rail",
            "MCDA Score",
        ]
        cell_rows = []
        for _, r in top5_sites.iterrows():
            aspect_val = float(r["mean_aspect_deg"])
            aspect_str = "Flat (<0.5%)" if aspect_val < 0 else f"{aspect_val:.0f}°"
            cell_rows.append(
                [
                    f"#{int(r['rank'])}",
                    str(r["plot_id"]),
                    str(r.get("flik_id", "N/A"))[-12:],
                    f"{float(r['net_area_ha']):.2f} ha",
                    f"{float(r['planned_capacity_mwp']):.2f} MWp",
                    f"{float(r['mean_slope_pct']):.1f}%",
                    aspect_str,
                    f"{float(r['dist_substation_m']) / 1000.0:.2f} km",
                    f"{float(r['dist_transport_min_m']) / 1000.0:.2f} km",
                    f"{float(r['composite_score']):.2f} / 100",
                ]
            )

        tbl = ax_tbl.table(
            cellText=cell_rows,
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
            bbox=[0.01, 0.05, 0.98, 0.88],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)
        for (row_i, col_j), cell in tbl.get_celld().items():
            if row_i == 0:
                cell.set_facecolor("#003566")
                cell.set_text_props(color="white", fontweight="bold")
                cell.set_edgecolor("#dee2e6")
            elif row_i == 1:
                cell.set_facecolor("#fff3b0")
                cell.set_text_props(fontweight="bold", color="#000814")
                cell.set_edgecolor("#adb5bd")
            else:
                cell.set_facecolor("#ffffff" if row_i % 2 == 0 else "#f1f3f5")
                cell.set_edgecolor("#dee2e6")

        ax_tbl.set_title(
            "Top 5 Ranked Candidate PV Sites — Multi-Criteria Decision Analysis (Grid 35% | Area 25% | Transport 25% | Orientation 15%)",
            fontsize=10,
            fontweight="bold",
            color="#003566",
            pad=4,
        )

        fig.savefig(out_path, dpi=250, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info("Saved Phase 2 static screening map -> %s", out_path)
        return out_path

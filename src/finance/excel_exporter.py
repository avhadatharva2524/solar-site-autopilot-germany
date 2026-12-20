"""
Phase 4.3: Investment-Committee Formatted Excel Workbook Exporter (`pandas` + `openpyxl`).
Phase 4.3: Formatierter Excel-Export des Finanzmodells, der Annahmen & Sensitivitätsanalysen.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.config import OUTPUTS_DIR
from src.energy.yield_simulator import Phase4YieldResult
from src.finance.financial_model import (
    FinancialAssumptions2026,
    PVFinancialModel,
    ScenarioFinancialResult,
)

logger = logging.getLogger(__name__)


class FinancialExcelExporter:
    """
    Exports the 2026 German PV & BESS financial model, yield summary, assumptions, 25-year DCF
    schedules, and +/- 20% sensitivity matrices into a professionally formatted `.xlsx` workbook.
    """

    NAVY_HEADER_FILL = PatternFill(start_color="003566", end_color="003566", fill_type="solid")
    SUBHEADER_FILL = PatternFill(start_color="1D3557", end_color="1D3557", fill_type="solid")
    ZEBRA_FILL = PatternFill(start_color="F8F9FA", end_color="F8F9FA", fill_type="solid")
    ACCENT_GOLD_FILL = PatternFill(start_color="FFF3B0", end_color="FFF3B0", fill_type="solid")
    POS_GREEN_FILL = PatternFill(start_color="D8F3DC", end_color="D8F3DC", fill_type="solid")
    NEG_RED_FILL = PatternFill(start_color="FFD6D6", end_color="FFD6D6", fill_type="solid")

    HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="003566")
    SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1D3557")
    BODY_FONT = Font(name="Calibri", size=10, bold=False, color="0F172A")
    BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="0F172A")

    THIN_BORDER = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    def __init__(self, outputs_dir: Path = OUTPUTS_DIR) -> None:
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def export_workbook(
        self,
        model: PVFinancialModel,
        scenarios: List[ScenarioFinancialResult],
        yield_result: Phase4YieldResult | None = None,
        filename: str = "financial_model_nordhausen_2026.xlsx",
    ) -> Path:
        """Build and format the multi-sheet Excel financial dossier."""
        out_path = self.outputs_dir / filename

        sens_eeg = model.run_sensitivity_analysis(revenue_scheme="EEG", with_bess=False)
        sens_ppa = model.run_sensitivity_analysis(revenue_scheme="PPA", with_bess=False)
        sens_ppa_bess = model.run_sensitivity_analysis(revenue_scheme="PPA", with_bess=True)

        wb = openpyxl.Workbook()
        # Remove default empty sheet after building structured sheets
        default_ws = wb.active

        self._build_executive_summary_sheet(wb, scenarios, yield_result)
        self._build_assumptions_sheet(wb, model.assumptions)
        self._build_sensitivity_sheet(wb, sens_eeg, sens_ppa, sens_ppa_bess)

        for scen in scenarios:
            safe_tab = f"CF_{scen.scenario_id}"[:31]
            self._build_cashflow_sheet(wb, safe_tab, scen)

        wb.remove(default_ws)
        wb.save(out_path)
        logger.info("Exported formatted financial model Excel workbook -> %s", out_path)
        return out_path

    def _build_executive_summary_sheet(
        self,
        wb: openpyxl.Workbook,
        scenarios: List[ScenarioFinancialResult],
        yield_result: Phase4YieldResult | None,
    ) -> None:
        ws = wb.create_sheet(title="Executive_Summary")
        ws.views.sheetView[0].showGridLines = True

        ws["A1"] = "LANDKREIS NORDHAUSEN (THURINGIA) — 2026 UTILITY-SCALE PV & BESS FINANCIAL MODEL"
        ws["A1"].font = self.TITLE_FONT
        ws["A2"] = "Scenario Comparison: EEG Tender (Ausschreibung) vs. Corporate PPA | With & Without Co-Located LFP BESS"
        ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="475569")

        start_row = 4
        ws.cell(row=start_row, column=1, value="1. SCENARIO KPI COMPARISON MATRIX").font = self.SECTION_FONT

        headers = [
            "Scenario Name",
            "Revenue Scheme",
            "BESS Config",
            "PV Capacity (MWp)",
            "BESS Capacity (MWh)",
            "WACC (%)",
            "Total CAPEX (EUR)",
            "Specific CAPEX (EUR/kWp)",
            "Year-1 OPEX (EUR/yr)",
            "Year-1 Net Export (MWh)",
            "Year-1 Effective Tariff (EUR/MWh)",
            "LCOE (EUR/MWh)",
            "LCOE (ct/kWh)",
            "Project NPV (EUR)",
            "Project IRR (%)",
            "Simple Payback (yrs)",
            "Discounted Payback (yrs)",
            "Profitability Index (x)",
        ]

        hdr_row = start_row + 1
        for col_idx, h_text in enumerate(headers, start=1):
            c = ws.cell(row=hdr_row, column=col_idx, value=h_text)
            c.fill = self.NAVY_HEADER_FILL
            c.font = self.HEADER_FONT
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = self.THIN_BORDER
        ws.row_dimensions[hdr_row].height = 28

        for s_idx, sc in enumerate(scenarios):
            r = hdr_row + 1 + s_idx
            vals = [
                sc.scenario_name,
                sc.revenue_scheme,
                "4 MW / 8 MWh LFP" if sc.with_bess else "No BESS",
                sc.capacity_mwp,
                sc.bess_capacity_mwh,
                sc.wacc_pct / 100.0,
                sc.total_capex_eur,
                sc.specific_capex_eur_per_kwp,
                sc.year1_opex_eur,
                sc.year1_net_generation_mwh,
                sc.tariff_year1_eur_per_mwh,
                sc.lcoe_eur_per_mwh,
                sc.lcoe_ct_per_kwh,
                sc.npv_eur,
                sc.irr_pct / 100.0,
                sc.simple_payback_years,
                sc.discounted_payback_years,
                sc.profitability_index,
            ]
            num_fmts = [
                "@", "@", "@", "0.00", "0.00", "0.00%",
                '#,##0 "€"', '#,##0.0 "€/kWp"', '#,##0 "€"', "#,##0.0",
                '#,##0.00 "€/MWh"', '#,##0.00 "€/MWh"', "0.00",
                '#,##0 "€"', "0.00%", "0.0", "0.0", "0.00",
            ]
            for c_idx, (val, fmt) in enumerate(zip(vals, num_fmts), start=1):
                cell = ws.cell(row=r, column=c_idx, value=val)
                cell.font = self.BOLD_FONT if c_idx in (1, 12, 14, 15) else self.BODY_FONT
                cell.number_format = fmt
                cell.border = self.THIN_BORDER
                cell.alignment = Alignment(
                    horizontal="left" if c_idx <= 3 else "right", vertical="center"
                )
                if c_idx == 14:
                    cell.fill = self.POS_GREEN_FILL if sc.npv_eur >= 0 else self.NEG_RED_FILL
                elif s_idx % 2 == 1:
                    cell.fill = self.ZEBRA_FILL

        # Optional Yield Comparison Block below KPI matrix
        if yield_result is not None:
            y_start = hdr_row + len(scenarios) + 3
            ws.cell(
                row=y_start,
                column=1,
                value=f"2. PVLIB / PVGIS YIELD SIMULATION SUMMARY (Weather Source: {yield_result.weather_source}, GHI = {yield_result.annual_ghi_kwh_m2:.1f} kWh/m²/yr)",
            ).font = self.SECTION_FONT

            y_headers = [
                "Mounting Configuration",
                "Tilt (°)",
                "Azimuth",
                "DC Capacity (MWp)",
                "AC Limit (MW)",
                "DC/AC Ratio",
                "Bifacial Gain (%)",
                "Annual AC Yield (MWh)",
                "Specific Yield (kWh/kWp)",
                "Performance Ratio (%)",
                "Morning/Evening Share (%)",
            ]
            yh_row = y_start + 1
            for col_idx, h_text in enumerate(y_headers, start=1):
                c = ws.cell(row=yh_row, column=col_idx, value=h_text)
                c.fill = self.SUBHEADER_FILL
                c.font = self.HEADER_FONT
                c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                c.border = self.THIN_BORDER

            for m_idx, ym in enumerate([yield_result.south_metrics, yield_result.east_west_metrics]):
                rr = yh_row + 1 + m_idx
                y_vals = [
                    ym.config_label,
                    ym.tilt_deg,
                    ym.azimuth_desc,
                    ym.dc_capacity_mwp,
                    ym.ac_capacity_mw,
                    ym.dc_ac_ratio,
                    ym.bifacial_gain_pct / 100.0,
                    ym.annual_ac_energy_mwh,
                    ym.specific_yield_kwh_per_kwp,
                    ym.performance_ratio_pct / 100.0,
                    ym.morning_evening_share_pct / 100.0,
                ]
                y_fmts = ["@", "0.0", "@", "0.00", "0.00", "0.00", "0.0%", "#,##0.0", "#,##0.0", "0.00%", "0.0%"]
                for c_idx, (val, fmt) in enumerate(zip(y_vals, y_fmts), start=1):
                    cell = ws.cell(row=rr, column=c_idx, value=val)
                    cell.font = self.BOLD_FONT if c_idx in (1, 9) else self.BODY_FONT
                    cell.number_format = fmt
                    cell.border = self.THIN_BORDER
                    if m_idx == 0:
                        cell.fill = self.ACCENT_GOLD_FILL

        ws.freeze_panes = "B6"
        self._autofit_columns(ws)

    def _build_assumptions_sheet(
        self, wb: openpyxl.Workbook, a: FinancialAssumptions2026
    ) -> None:
        ws = wb.create_sheet(title="Assumptions_2026")
        ws["A1"] = "2026 GERMAN PV & CO-LOCATED BESS MARKET ASSUMPTIONS & INTERVIEW JUSTIFICATIONS"
        ws["A1"].font = self.TITLE_FONT

        rows = [
            ("Plant Reference Capacity", a.plant_capacity_mwp, "MWp", "5-10 MWp utility-scale grid connection basis (20 kV UW Nordhausen)"),
            ("Baseline Specific Yield (South Optimal)", a.specific_yield_kwh_per_kwp, "kWh/kWp/yr", "Simulated via pvlib + EU JRC PVGIS TMY for Nordhausen (51.505°N, 10.791°E)"),
            ("Project Operational Lifetime", a.project_lifetime_years, "Years", "Standard N-type glass-glass module warranty & 20+5 yr agricultural land lease"),
            ("Annual PV Degradation Rate", a.pv_degradation_rate_yr * 100, "%/yr", "Modern N-Type TOPCon glass-glass bifacial linear degradation (0.40%/yr)"),
            ("PV Turnkey CAPEX", a.pv_capex_eur_per_kwp, "EUR/kWp", "2026 German utility benchmark (600-750 EUR/kWp): Modules 135, Racking 95, WR/BOS 95, EPC 155, MV Grid 95, Dev 75"),
            ("PV Fixed OPEX (Year 1)", a.pv_fixed_opex_eur_per_kwp_yr, "EUR/kWp/yr", "Technical O&M, land lease (~3,500 EUR/ha/yr), insurance, direct marketing fee"),
            ("§ 6 EEG Municipal Participation", a.eeg_municipal_fee_eur_per_mwh, "EUR/MWh", "0.2 ct/kWh municipal revenue sharing (§ 6 EEG Kommunale Beteiligung) for local B-Plan acceptance"),
            ("OPEX Annual Inflation", a.opex_inflation_rate_yr * 100, "%/yr", "ECB medium-term target inflation rate"),
            ("Co-Located BESS Sizing", a.plant_capacity_mwp * a.bess_power_ratio_mw_per_mwp * a.bess_duration_hours, "MWh", "4.0 MW / 8.0 MWh (2-hour LFP) meeting § 39n EEG InnAusV >= 25% power & >= 2h rule"),
            ("BESS Turnkey CAPEX (2026 LFP)", a.bess_capex_eur_per_kwh, "EUR/kWh", "2026 utility LFP container + PCS + EMS + MV skid integration"),
            ("BESS Fixed OPEX & Augmentation", a.bess_fixed_opex_eur_per_kwh_yr, "EUR/kWh/yr", "Annualized BESS O&M, HVAC, EMS, and cell augmentation reserve"),
            ("BESS AC-AC Round-Trip Efficiency", a.bess_roundtrip_efficiency * 100, "%", "Utility LFP container including PCS & MV step-up losses"),
            ("§ 51 EEG Negative-Price Share", a.negative_price_curtailment_share * 100, "%", "Unremunerated midday generation during negative EPEX Spot hours without storage (Solarpaket I)"),
            ("EEG Tender Award (PV-Only, 20 yrs)", a.eeg_pv_only_award_eur_per_mwh, "EUR/MWh", "Derived from 2025/2026 BNetzA FF-PV pay-as-bid clearing averages (~5.9-6.3 ct/kWh below ~6.8 ct ceiling)"),
            ("EEG Innovation Tender Award (PV+BESS)", a.eeg_innovation_bess_award_eur_per_mwh, "EUR/MWh", "BNetzA § 39n EEG Innovationsausschreibung hybrid clearing tariff (20-year tenor)"),
            ("Corporate PPA Price (PV-Only, 15 yrs)", a.ppa_pv_only_price_eur_per_mwh, "EUR/MWh", "EEX Phelix-DE Base (~82 EUR/MWh) x Solar Capture Factor (0.75) + HKN Green Certs (~3.5 EUR/MWh) - fees"),
            ("Shaped Hybrid PPA Price (PV+BESS)", a.ppa_shaped_bess_price_eur_per_mwh, "EUR/MWh", "Midday-to-evening BESS shaping lifts effective profile factor from ~0.75 to ~0.92"),
            ("WACC — EEG Tender Scenario", a.wacc_eeg * 100, "%", "Lower WACC enabled by ~75-80% KfW 270 non-recourse project debt on 20-year sovereign German tariff"),
            ("WACC — Corporate PPA Scenario", a.wacc_ppa * 100, "%", "Higher WACC reflecting corporate offtaker credit & Years 16-25 merchant tail (~65% debt sizing)"),
        ]

        headers = ["Parameter", "2026 Assumption", "Unit", "Technical / Regulatory Derivation (Interview Justification)"]
        for c_idx, h in enumerate(headers, start=1):
            c = ws.cell(row=3, column=c_idx, value=h)
            c.fill = self.NAVY_HEADER_FILL
            c.font = self.HEADER_FONT
            c.border = self.THIN_BORDER

        for idx, (pname, pval, punit, pjust) in enumerate(rows, start=4):
            vals = [pname, pval, punit, pjust]
            for c_idx, v in enumerate(vals, start=1):
                cell = ws.cell(row=idx, column=c_idx, value=v)
                cell.font = self.BOLD_FONT if c_idx == 1 else self.BODY_FONT
                cell.border = self.THIN_BORDER
                if c_idx == 2:
                    cell.number_format = "#,##0.00"
                if idx % 2 == 1:
                    cell.fill = self.ZEBRA_FILL

        ws.freeze_panes = "A4"
        self._autofit_columns(ws, max_width=78)

    def _build_sensitivity_sheet(
        self,
        wb: openpyxl.Workbook,
        sens_eeg: Dict[str, pd.DataFrame],
        sens_ppa: Dict[str, pd.DataFrame],
        sens_ppa_bess: Dict[str, pd.DataFrame],
    ) -> None:
        ws = wb.create_sheet(title="Sensitivity_Analysis")
        ws["A1"] = "SENSITIVITY ANALYSIS (+/- 20% CAPEX, SPECIFIC YIELD & ELECTRICITY PRICES)"
        ws["A1"].font = self.TITLE_FONT

        cursor = 3
        cursor = self._write_df_block(
            ws,
            start_row=cursor,
            title="1. ONE-WAY SENSITIVITY (+/- 20%) — CORPORATE PPA (PV ONLY)",
            df=sens_ppa["one_way"],
        )
        cursor = self._write_df_block(
            ws,
            start_row=cursor + 2,
            title="2. ONE-WAY SENSITIVITY (+/- 20%) — EEG TENDER (PV ONLY)",
            df=sens_eeg["one_way"],
        )
        cursor = self._write_df_block(
            ws,
            start_row=cursor + 2,
            title="3. TWO-WAY PROJECT IRR (%) MATRIX (CAPEX vs. PPA PRICE) — CORPORATE PPA (PV ONLY)",
            df=sens_ppa["two_way_irr"],
        )
        cursor = self._write_df_block(
            ws,
            start_row=cursor + 2,
            title="4. TWO-WAY PROJECT IRR (%) MATRIX (CAPEX vs. PPA PRICE) — CORPORATE PPA + CO-LOCATED BESS",
            df=sens_ppa_bess["two_way_irr"],
        )
        self._write_df_block(
            ws,
            start_row=cursor + 2,
            title="5. TWO-WAY PROJECT NPV (EUR) MATRIX (CAPEX vs. PPA PRICE) — CORPORATE PPA (PV ONLY)",
            df=sens_ppa["two_way_npv"],
        )
        self._autofit_columns(ws)

    def _build_cashflow_sheet(
        self,
        wb: openpyxl.Workbook,
        sheet_title: str,
        scen: ScenarioFinancialResult,
    ) -> None:
        ws = wb.create_sheet(title=sheet_title)
        ws["A1"] = f"25-YEAR DISCOUNTED CASH-FLOW SCHEDULE — {scen.scenario_name.upper()}"
        ws["A1"].font = self.TITLE_FONT
        ws["A2"] = (
            f"CAPEX: {scen.total_capex_eur:,.0f} EUR | WACC: {scen.wacc_pct:.2f}% | "
            f"LCOE: {scen.lcoe_eur_per_mwh:.2f} EUR/MWh | NPV: {scen.npv_eur:,.0f} EUR | IRR: {scen.irr_pct:.2f}%"
        )
        ws["A2"].font = self.BOLD_FONT

        self._write_df_block(ws, start_row=4, title="Annual Cash-Flow Projection (EUR)", df=scen.cashflow_df)
        ws.freeze_panes = "B6"
        self._autofit_columns(ws)

    def _write_df_block(
        self,
        ws,
        start_row: int,
        title: str,
        df: pd.DataFrame,
    ) -> int:
        ws.cell(row=start_row, column=1, value=title).font = self.SECTION_FONT
        hdr_row = start_row + 1

        for c_idx, col_name in enumerate(df.columns, start=1):
            c = ws.cell(row=hdr_row, column=c_idx, value=str(col_name))
            c.fill = self.NAVY_HEADER_FILL
            c.font = self.HEADER_FONT
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = self.THIN_BORDER

        for r_offset, (_, row_series) in enumerate(df.iterrows()):
            r_num = hdr_row + 1 + r_offset
            is_base = str(row_series.iloc[0]).endswith(" 0%") or (
                "variation_pct" in df.columns and int(row_series["variation_pct"]) == 0
            )
            for c_idx, col_name in enumerate(df.columns, start=1):
                val = row_series[col_name]
                if hasattr(val, "item"):
                    val = val.item()
                cell = ws.cell(row=r_num, column=c_idx, value=val)
                cell.border = self.THIN_BORDER
                cell.font = self.BOLD_FONT if (is_base or c_idx == 1) else self.BODY_FONT

                col_low = str(col_name).lower()
                if isinstance(val, (int, float)):
                    if "eur" in col_low or "npv" in col_low:
                        cell.number_format = '#,##0 "€"' if abs(val) >= 1000 else "#,##0.00"
                    elif "irr" in col_low or "Price " in str(col_name):
                        # Distinguish IRR matrix cells vs NPV matrix cells by magnitude
                        if abs(val) < 100.0:
                            cell.number_format = '0.00"%"'
                        else:
                            cell.number_format = '#,##0 "€"'
                    elif "mwh" in col_low:
                        cell.number_format = "#,##0.1"
                    elif "factor" in col_low:
                        cell.number_format = "0.0000"
                    elif "year" == col_low or "pct" in col_low:
                        cell.number_format = "0"

                if is_base:
                    cell.fill = self.ACCENT_GOLD_FILL
                elif r_offset % 2 == 1:
                    cell.fill = self.ZEBRA_FILL

        return hdr_row + len(df)

    @staticmethod
    def _autofit_columns(ws, max_width: int = 34) -> None:
        for col_cells in ws.columns:
            col_letter = get_column_letter(col_cells[0].column)
            best = 11
            for c in col_cells:
                if c.row <= 2:
                    continue
                txt = str(c.value) if c.value is not None else ""
                best = max(best, min(len(txt) + 4, max_width))
            ws.column_dimensions[col_letter].width = best

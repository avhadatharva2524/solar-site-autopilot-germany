"""
Phase 4.2: Utility-Scale PV & Co-Located BESS Financial Model (2026 German Market Assumptions).
Phase 4.2: Finanzmodell für FF-PV & Co-Location-Speicher (EEG-Ausschreibung vs. Corporate PPA).

INTERVIEW CONTEXT — HOW EEG TENDER LIMITS & PPA PRICES WERE DERIVED:
--------------------------------------------------------------------
1. 2026 Utility-Scale PV CAPEX (~650 EUR/kWp Base, 600-750 EUR/kWp Range):
   - EN: Following the 2023-2025 global polysilicon & N-type TOPCon module price reset (~0.11-0.14
     EUR/Wp), German 5-10 MWp turnkey EPC costs in 2026 break down into:
       * N-Type Bifacial Modules (620 Wp)         : 135 EUR/kWp
       * Driven Steel 2P Mounting Substructure    :  95 EUR/kWp
       * 1,500V String Inverters & DC/LV BOS      :  95 EUR/kWp
       * Civil Works, Roads, Fence & EPC Assembly : 155 EUR/kWp
       * 20 kV Transformer Station & ~2 km MV Line:  95 EUR/kWp
       * B-Plan Permitting (§ 12 BauGB) & Dev Fees:  75 EUR/kWp
       --------------------------------------------------------
       * Total Base PV Turnkey CAPEX              : 650 EUR/kWp

2. Derivation of EEG Tender Tariff Assumptions (EEG 2023 / Solarpaket I - 2026 BNetzA Rounds):
   - EN: Under §§ 37-37d EEG, ground-mounted PV > 1 MWp must compete in pay-as-bid tenders run by
     the Federal Network Agency (Bundesnetzagentur - BNetzA) three times per year (Mar/Jul/Dec).
     After BNetzA's 2024 Solarpaket I ceiling peak (7.37 ct/kWh), oversubscribed 2025/2026 tender
     rounds pushed volume-weighted award prices ("mengengewichteter Zuschlagswert") to ~5.9-6.3
     ct/kWh -> modeled at **61.50 EUR/MWh (6.15 ct/kWh)** fixed for 20 years.
   - Crucial § 51 EEG Negative-Price Clawback ("Solarpaket I"): During hours with negative EPEX
     Spot day-ahead prices, the EEG market premium drops to zero! Without BESS, ~6.0% of annual
     midday PV output falls into negative hours.
   - Co-Located PV + BESS ("Innovationsausschreibung" under § 39n EEG & InnAusV): Requires BESS
     power >= 25% of PV capacity and >= 2 h duration (here 4.0 MW / 8.0 MWh on 10 MWp). Innovation
     tenders have a higher BNetzA ceiling (~8.75-9.00 ct/kWh) and clear around **74.50 EUR/MWh**,
     while shifting negative-hour midday generation into positive evening peak hours!
   - § 6 EEG Municipal Participation ("Kommunale Beteiligung"): 0.2 ct/kWh (2.00 EUR/MWh) paid to
     host municipalities within a 2.5 km radius — mandatory best practice for B-Plan acceptance.

3. Derivation of Corporate PPA Price Assumptions (15-Year German Utility-Scale Green PPA):
   - EN: Derived bottom-up from 2026 EEX Phelix-DE Power Base Futures (~82 EUR/MWh long-term
     strip) x German Solar Profile Capture Factor ("Marktwertfaktor Solar" ~0.75 due to >100 GWp
     German PV midday cannibalization) = 61.5 EUR/MWh + Guarantees of Origin ("Herkunftsnachweise
     / HKN" ~3.5 EUR/MWh) - balancing/structuring fee (~1.0 EUR/MWh) = **64.00 EUR/MWh** (with
     1.0%/yr partial CPI escalation over a 15-year tenor, followed by Years 16-25 merchant tail).
   - With Co-Located BESS (Shaped Hybrid PPA): Shifting midday peaks into 17:00-21:00 evening
     ramps lifts the effective capture factor from ~0.75 to ~0.92, supporting a **75.00 EUR/MWh**
     Shaped Corporate PPA plus evening arbitrage spread uplift!

4. WACC Differentiation (EEG 5.20% vs. Corporate PPA 5.90%):
   - EN: A 20-year sovereign-backed German EEG floor secures ~75-80% non-recourse project finance
     leverage (e.g., KfW 270) at ~4.1% debt cost -> **5.20% WACC**. A 15-year Corporate PPA carries
     offtaker credit risk and a 10-year merchant tail -> ~65% leverage -> **5.90% WACC**.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import numpy_financial as npf
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FinancialAssumptions2026:
    """
    2026 German Utility-Scale PV & Co-Located LFP BESS Project Finance Assumptions.
    Marktübliche Projektfinanzierungs-Annahmen 2026 für Freiflächen-PV & BESS in Deutschland.
    """

    # Technical & Scale Basis
    plant_capacity_mwp: float = 10.00
    specific_yield_kwh_per_kwp: float = 1145.0  # Overridden dynamically by Phase 4.1 pvlib output!
    project_lifetime_years: int = 25
    pv_degradation_rate_yr: float = 0.0040      # 0.40%/yr N-Type TOPCon glass-glass degradation

    # PV CAPEX & OPEX (2026 German Utility-Scale Market)
    pv_capex_eur_per_kwp: float = 635.0         # Within 600-750 EUR/kWp 2026 utility benchmark
    pv_fixed_opex_eur_per_kwp_yr: float = 12.50 # O&M, land lease (~3.5k EUR/ha), insurance, DV fee
    eeg_municipal_fee_eur_per_mwh: float = 2.00 # § 6 EEG Kommunale Beteiligung (0.2 ct/kWh)
    opex_inflation_rate_yr: float = 0.020       # 2.0%/yr ECB target inflation

    # Co-Located BESS Parameters (InnAusV >= 25% power, 2-hour LFP container system: 4 MW / 8 MWh)
    bess_power_ratio_mw_per_mwp: float = 0.40   # 4.0 MW BESS on 10.0 MWp PV
    bess_duration_hours: float = 2.0            # 8.0 MWh storage capacity
    bess_capex_eur_per_kwh: float = 210.0       # 2026 turnkey utility LFP container + PCS + EMS
    bess_fixed_opex_eur_per_kwh_yr: float = 4.50  # Includes O&M + annualized cell augmentation
    bess_roundtrip_efficiency: float = 0.88     # 88% AC-to-AC round-trip efficiency
    bess_annual_cycles: float = 260.0           # Solar peak-shifting cycles per year
    bess_degradation_rate_yr: float = 0.010     # Net capacity fade after augmentation schedule

    # Market & Tariff Assumptions
    negative_price_curtailment_share: float = 0.060  # 6.0% unremunerated midday MWh (§ 51 EEG)

    # Scenario A: EEG Tender (20-year statutory tenor + 5-year merchant tail)
    eeg_pv_only_award_eur_per_mwh: float = 64.50     # 6.45 ct/kWh BNetzA FF-PV tender award (<6.80 ct ceiling)
    eeg_innovation_bess_award_eur_per_mwh: float = 77.50  # 7.75 ct/kWh § 39n EEG InnAusV award (<8.75 ct ceiling)
    eeg_tenor_years: int = 20
    wacc_eeg: float = 0.0520                         # 5.20% nominal WACC (high KfW debt leverage)

    # Scenario B: Corporate PPA (15-year contract tenor + 10-year merchant tail)
    ppa_pv_only_price_eur_per_mwh: float = 67.50     # Pay-as-Produced Green PPA incl. HKN
    ppa_shaped_bess_price_eur_per_mwh: float = 78.50 # Shaped Hybrid PPA (higher capture profile)
    ppa_escalation_rate_yr: float = 0.012            # 1.2%/yr partial contractual CPI indexation
    ppa_tenor_years: int = 15
    wacc_ppa: float = 0.0590                         # 5.90% nominal WACC (merchant tail & credit)

    # Post-subsidy / Post-PPA Merchant Tail & BESS Evening Arbitrage Uplift
    merchant_solar_capture_eur_per_mwh: float = 58.00
    merchant_escalation_rate_yr: float = 0.015
    bess_arbitrage_uplift_eur_per_mwh_shifted: float = 28.00  # Evening peak spread bonus on shifted MWh


@dataclass
class ScenarioFinancialResult:
    """Complete KPI summary and 25-year cash-flow schedule for one scenario variation."""

    scenario_id: str
    scenario_name: str
    revenue_scheme: str       # "EEG Tender" or "Corporate PPA"
    with_bess: bool
    capacity_mwp: float
    bess_capacity_mwh: float
    wacc_pct: float
    pv_capex_eur: float
    bess_capex_eur: float
    total_capex_eur: float
    specific_capex_eur_per_kwp: float
    year1_opex_eur: float
    year1_net_generation_mwh: float
    year1_revenue_eur: float
    tariff_year1_eur_per_mwh: float
    lcoe_eur_per_mwh: float
    lcoe_ct_per_kwh: float
    npv_eur: float
    irr_pct: float
    simple_payback_years: float
    discounted_payback_years: float
    profitability_index: float
    cashflow_df: pd.DataFrame


class PVFinancialModel:
    """
    Discounted Cash-Flow (DCF) Engine calculating CAPEX, OPEX, LCOE, NPV, IRR, and +/- 20%
    Sensitivity Matrices across EEG Tender vs. Corporate PPA (with and without BESS).
    """

    def __init__(
        self, assumptions: FinancialAssumptions2026 = FinancialAssumptions2026()
    ) -> None:
        self.assumptions = assumptions

    def evaluate_scenario(
        self,
        revenue_scheme: str,
        with_bess: bool,
        capex_multiplier: float = 1.0,
        yield_multiplier: float = 1.0,
        price_multiplier: float = 1.0,
    ) -> ScenarioFinancialResult:
        """
        Evaluate a 25-year DCF financial projection for a given scheme & BESS configuration.

        Parameters
        ----------
        revenue_scheme:
            `"EEG"` (EEG Tender / Innovationsausschreibung) or `"PPA"` (Corporate PPA).
        with_bess:
            `False` for PV-only, `True` for Co-Located PV + 2h LFP BESS.
        capex_multiplier, yield_multiplier, price_multiplier:
            Dimensionless scaling factors (e.g., 0.80 .. 1.20 for +/- 20% sensitivity analysis).
        """
        a = self.assumptions
        scheme_up = revenue_scheme.strip().upper()
        if scheme_up not in ("EEG", "PPA"):
            raise ValueError(f"Unsupported revenue_scheme '{revenue_scheme}'; use 'EEG' or 'PPA'.")

        cap_kwp = a.plant_capacity_mwp * 1_000.0
        bess_mw = a.plant_capacity_mwp * a.bess_power_ratio_mw_per_mwp if with_bess else 0.0
        bess_mwh = bess_mw * a.bess_duration_hours if with_bess else 0.0
        bess_kwh = bess_mwh * 1_000.0

        # 1. CAPEX Calculation (Year 0)
        pv_capex = cap_kwp * a.pv_capex_eur_per_kwp * capex_multiplier
        bess_capex = bess_kwh * a.bess_capex_eur_per_kwh * capex_multiplier
        total_capex = pv_capex + bess_capex

        wacc = a.wacc_eeg if scheme_up == "EEG" else a.wacc_ppa
        spec_yield = a.specific_yield_kwh_per_kwp * yield_multiplier

        # 2. Build Year 0 .. Year N Annual Cash-Flow Schedule
        n_years = a.project_lifetime_years
        rows: List[Dict] = [
            {
                "year": 0,
                "gross_pv_mwh": 0.0,
                "curtailed_neg_price_mwh": 0.0,
                "bess_shifted_mwh": 0.0,
                "net_exported_mwh": 0.0,
                "effective_tariff_eur_mwh": 0.0,
                "gross_revenue_eur": 0.0,
                "fixed_opex_eur": 0.0,
                "municipal_eeg6_fee_eur": 0.0,
                "total_opex_eur": 0.0,
                "capex_eur": round(total_capex, 2),
                "net_cashflow_eur": round(-total_capex, 2),
                "discount_factor": 1.0,
                "discounted_cashflow_eur": round(-total_capex, 2),
            }
        ]

        pv_discounted_cost_sum = total_capex
        pv_discounted_mwh_sum = 0.0

        for yr in range(1, n_years + 1):
            deg_pv = (1.0 - a.pv_degradation_rate_yr) ** (yr - 1)
            gross_mwh = a.plant_capacity_mwp * spec_yield * deg_pv

            if not with_bess:
                # Without storage, midday negative-price hours (§ 51 EEG / spot cannibalization)
                # cause unremunerated/curtailed energy
                curtailed_mwh = gross_mwh * a.negative_price_curtailment_share
                bess_shifted_mwh = 0.0
                net_export_mwh = gross_mwh - curtailed_mwh
            else:
                # Co-located 2h BESS absorbs negative-price midday MWh + daily solar peak clipping
                deg_bess = (1.0 - a.bess_degradation_rate_yr) ** (yr - 1)
                max_bess_charged_mwh = min(
                    bess_mwh * deg_bess * a.bess_annual_cycles,
                    0.35 * gross_mwh,
                )
                # Round-trip efficiency loss (12%) on energy cycled through BESS
                bess_rte_loss_mwh = max_bess_charged_mwh * (1.0 - a.bess_roundtrip_efficiency)
                bess_shifted_mwh = max_bess_charged_mwh * a.bess_roundtrip_efficiency
                curtailed_mwh = bess_rte_loss_mwh
                net_export_mwh = gross_mwh - bess_rte_loss_mwh

            # Tariff & Revenue Determination
            if scheme_up == "EEG":
                if yr <= a.eeg_tenor_years:
                    base_tariff = (
                        a.eeg_innovation_bess_award_eur_per_mwh
                        if with_bess
                        else a.eeg_pv_only_award_eur_per_mwh
                    ) * price_multiplier
                else:
                    # Post-Year-20 Merchant Tail
                    base_tariff = (
                        a.merchant_solar_capture_eur_per_mwh
                        * ((1.0 + a.merchant_escalation_rate_yr) ** (yr - a.eeg_tenor_years))
                        * price_multiplier
                    )
            else:
                if yr <= a.ppa_tenor_years:
                    ppa_base = (
                        a.ppa_shaped_bess_price_eur_per_mwh
                        if with_bess
                        else a.ppa_pv_only_price_eur_per_mwh
                    )
                    base_tariff = (
                        ppa_base
                        * ((1.0 + a.ppa_escalation_rate_yr) ** (yr - 1))
                        * price_multiplier
                    )
                else:
                    base_tariff = (
                        a.merchant_solar_capture_eur_per_mwh
                        * ((1.0 + a.merchant_escalation_rate_yr) ** (yr - a.ppa_tenor_years))
                        * price_multiplier
                    )

            # Additional intraday/evening spread capture earned on BESS-shifted MWh
            arbitrage_bonus_eur = (
                bess_shifted_mwh * a.bess_arbitrage_uplift_eur_per_mwh_shifted * price_multiplier
                if with_bess
                else 0.0
            )
            gross_rev_eur = net_export_mwh * base_tariff + arbitrage_bonus_eur
            eff_tariff = gross_rev_eur / max(net_export_mwh, 1.0)

            # Annual OPEX (escalated by inflation) + § 6 EEG Municipal Participation (2 EUR/MWh)
            infl_factor = (1.0 + a.opex_inflation_rate_yr) ** (yr - 1)
            fixed_opex = (
                cap_kwp * a.pv_fixed_opex_eur_per_kwp_yr
                + bess_kwh * a.bess_fixed_opex_eur_per_kwh_yr
            ) * infl_factor
            municipal_fee = net_export_mwh * a.eeg_municipal_fee_eur_per_mwh
            total_opex = fixed_opex + municipal_fee

            net_cf = gross_rev_eur - total_opex
            disc_factor = 1.0 / ((1.0 + wacc) ** yr)
            disc_cf = net_cf * disc_factor

            pv_discounted_cost_sum += total_opex * disc_factor
            pv_discounted_mwh_sum += net_export_mwh * disc_factor

            rows.append(
                {
                    "year": yr,
                    "gross_pv_mwh": round(gross_mwh, 1),
                    "curtailed_neg_price_mwh": round(curtailed_mwh, 1),
                    "bess_shifted_mwh": round(bess_shifted_mwh, 1),
                    "net_exported_mwh": round(net_export_mwh, 1),
                    "effective_tariff_eur_mwh": round(eff_tariff, 2),
                    "gross_revenue_eur": round(gross_rev_eur, 2),
                    "fixed_opex_eur": round(fixed_opex, 2),
                    "municipal_eeg6_fee_eur": round(municipal_fee, 2),
                    "total_opex_eur": round(total_opex, 2),
                    "capex_eur": 0.0,
                    "net_cashflow_eur": round(net_cf, 2),
                    "discount_factor": round(disc_factor, 5),
                    "discounted_cashflow_eur": round(disc_cf, 2),
                }
            )

        cf_df = pd.DataFrame(rows)
        cf_df["cumulative_cashflow_eur"] = cf_df["net_cashflow_eur"].cumsum().round(2)
        cf_df["cumulative_discounted_cf_eur"] = cf_df["discounted_cashflow_eur"].cumsum().round(2)

        # 3. Core Financial KPIs: LCOE, NPV, IRR, Payback
        lcoe_eur_mwh = pv_discounted_cost_sum / max(pv_discounted_mwh_sum, 1.0)
        lcoe_ct_kwh = lcoe_eur_mwh / 10.0

        cashflows = cf_df["net_cashflow_eur"].to_numpy(dtype=float)
        npv_val = float(npf.npv(wacc, cashflows))
        irr_raw = float(npf.irr(cashflows))
        irr_pct = irr_raw * 100.0 if not np.isnan(irr_raw) else 0.0

        simple_pb = self._interpolate_payback(cf_df["year"].to_numpy(), cf_df["cumulative_cashflow_eur"].to_numpy())
        disc_pb = self._interpolate_payback(cf_df["year"].to_numpy(), cf_df["cumulative_discounted_cf_eur"].to_numpy())
        prof_index = (npv_val + total_capex) / max(total_capex, 1.0)

        scheme_label = "EEG Tender" if scheme_up == "EEG" else "Corporate PPA"
        bess_suffix = "PV + BESS (4 MW / 8 MWh)" if with_bess else "PV Only"
        scen_id = f"{scheme_up}_{'BESS' if with_bess else 'PV_ONLY'}"
        scen_name = f"{scheme_label} — {bess_suffix}"

        return ScenarioFinancialResult(
            scenario_id=scen_id,
            scenario_name=scen_name,
            revenue_scheme=scheme_label,
            with_bess=with_bess,
            capacity_mwp=round(a.plant_capacity_mwp, 2),
            bess_capacity_mwh=round(bess_mwh, 2),
            wacc_pct=round(wacc * 100.0, 2),
            pv_capex_eur=round(pv_capex, 0),
            bess_capex_eur=round(bess_capex, 0),
            total_capex_eur=round(total_capex, 0),
            specific_capex_eur_per_kwp=round(total_capex / cap_kwp, 1),
            year1_opex_eur=round(float(cf_df.loc[1, "total_opex_eur"]), 0),
            year1_net_generation_mwh=round(float(cf_df.loc[1, "net_exported_mwh"]), 1),
            year1_revenue_eur=round(float(cf_df.loc[1, "gross_revenue_eur"]), 0),
            tariff_year1_eur_per_mwh=round(float(cf_df.loc[1, "effective_tariff_eur_mwh"]), 2),
            lcoe_eur_per_mwh=round(lcoe_eur_mwh, 2),
            lcoe_ct_per_kwh=round(lcoe_ct_kwh, 2),
            npv_eur=round(npv_val, 0),
            irr_pct=round(irr_pct, 2),
            simple_payback_years=round(simple_pb, 1),
            discounted_payback_years=round(disc_pb, 1),
            profitability_index=round(prof_index, 2),
            cashflow_df=cf_df,
        )

    def run_all_base_scenarios(self) -> List[ScenarioFinancialResult]:
        """Evaluate all 4 required scenario combinations (EEG/PPA x Without/With BESS)."""
        return [
            self.evaluate_scenario("EEG", with_bess=False),
            self.evaluate_scenario("EEG", with_bess=True),
            self.evaluate_scenario("PPA", with_bess=False),
            self.evaluate_scenario("PPA", with_bess=True),
        ]

    def run_sensitivity_analysis(
        self,
        revenue_scheme: str = "PPA",
        with_bess: bool = False,
        variations_pct: Tuple[int, ...] | List[int] = (-20, -10, -5, 0, 5, 10, 20),
    ) -> Dict[str, pd.DataFrame]:
        """
        Perform one-way (+/- 20% CAPEX, Yield, Electricity Price) and two-way (CAPEX x Price)
        sensitivity analyses returning clean tabular DataFrames for Excel & Streamlit charts.
        """
        one_way_rows: List[Dict] = []
        param_map = [
            ("CAPEX", "capex_multiplier"),
            ("Specific Yield", "yield_multiplier"),
            ("Electricity Price", "price_multiplier"),
        ]

        for param_label, kwarg_name in param_map:
            for pct in variations_pct:
                mult = 1.0 + (pct / 100.0)
                kwargs = {
                    "capex_multiplier": 1.0,
                    "yield_multiplier": 1.0,
                    "price_multiplier": 1.0,
                }
                kwargs[kwarg_name] = mult
                res = self.evaluate_scenario(
                    revenue_scheme=revenue_scheme,
                    with_bess=with_bess,
                    **kwargs,
                )
                one_way_rows.append(
                    {
                        "parameter": param_label,
                        "variation_pct": pct,
                        "variation_label": f"{pct:+d}%",
                        "multiplier": round(mult, 2),
                        "lcoe_eur_per_mwh": res.lcoe_eur_per_mwh,
                        "npv_eur": res.npv_eur,
                        "irr_pct": res.irr_pct,
                        "simple_payback_years": res.simple_payback_years,
                    }
                )
        one_way_df = pd.DataFrame(one_way_rows)

        # Two-Way Matrix: CAPEX (-20%..+20%) vs. Electricity Price (-20%..+20%) -> IRR (%)
        grid_steps = [-20, -10, 0, 10, 20]
        irr_matrix_rows = []
        npv_matrix_rows = []
        for cap_pct in grid_steps:
            irr_row: Dict[str, float | str] = {"CAPEX \\ Price": f"CAPEX {cap_pct:+d}%"}
            npv_row: Dict[str, float | str] = {"CAPEX \\ Price": f"CAPEX {cap_pct:+d}%"}
            for pr_pct in grid_steps:
                res = self.evaluate_scenario(
                    revenue_scheme=revenue_scheme,
                    with_bess=with_bess,
                    capex_multiplier=1.0 + cap_pct / 100.0,
                    price_multiplier=1.0 + pr_pct / 100.0,
                )
                col_key = f"Price {pr_pct:+d}%"
                irr_row[col_key] = res.irr_pct
                npv_row[col_key] = res.npv_eur
            irr_matrix_rows.append(irr_row)
            npv_matrix_rows.append(npv_row)

        return {
            "one_way": one_way_df,
            "two_way_irr": pd.DataFrame(irr_matrix_rows),
            "two_way_npv": pd.DataFrame(npv_matrix_rows),
        }

    @staticmethod
    def _interpolate_payback(years: np.ndarray, cum_cf: np.ndarray) -> float:
        """Compute exact fractional year when cumulative cash flow crosses 0 EUR."""
        pos_idx = np.where(cum_cf >= 0.0)[0]
        if len(pos_idx) == 0:
            return float(years[-1]) + 5.0
        first_pos = int(pos_idx[0])
        if first_pos == 0:
            return 0.0
        prev_cf = float(cum_cf[first_pos - 1])
        curr_cf = float(cum_cf[first_pos])
        frac = abs(prev_cf) / max(curr_cf - prev_cf, 1.0)
        return float(years[first_pos - 1]) + frac

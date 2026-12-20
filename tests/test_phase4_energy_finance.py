"""
Phase 4 Automated Verification Suite: `pvlib` South vs. East-West Yield Simulation,
2026 German Financial Model (EEG vs. PPA, with/without BESS), +/- 20% Sensitivity, & Excel Export.
"""

from __future__ import annotations

from pathlib import Path

import openpyxl

from src.energy.yield_simulator import PVGISTMYClient, PVLibYieldSimulator
from src.finance.excel_exporter import FinancialExcelExporter
from src.finance.financial_model import FinancialAssumptions2026, PVFinancialModel


def test_pvlib_south_vs_east_west_yield_simulation(tmp_path: Path) -> None:
    """
    Verify 8,760-hour TMY simulation in `pvlib`:
    - South Optimal (32°) achieves realistic Nordhausen specific yield (950 - 1,200 kWh/kWp)
    - South Optimal outperforms East-West (12°) in annual kWh/kWp, while East-West delivers a
      higher morning/evening shoulder generation share (<10:00 or >=15:00 CET)
    - Monthly and summary CSV files are exported cleanly
    """
    tmy_client = PVGISTMYClient(processed_dir=tmp_path, offline_mode=True)
    tmy_df, src = tmy_client.fetch_tmy(use_cached=False)
    assert len(tmy_df) == 8760
    assert src == "SYNTHETIC_TMY_FALLBACK"

    sim = PVLibYieldSimulator(plant_capacity_mwp=10.0, outputs_dir=tmp_path)
    res = sim.simulate_comparison(tmy_df=tmy_df, weather_source=src)

    assert res.monthly_csv_path.exists()
    assert res.summary_csv_path.exists()
    assert len(res.monthly_comparison_df) == 12

    south_y = res.south_metrics.specific_yield_kwh_per_kwp
    ew_y = res.east_west_metrics.specific_yield_kwh_per_kwp
    assert 950.0 <= south_y <= 1220.0
    assert 820.0 <= ew_y <= 1100.0
    assert south_y > ew_y
    assert res.east_west_metrics.morning_evening_share_pct > res.south_metrics.morning_evening_share_pct


def test_financial_model_scenarios_sensitivities_and_excel_export(tmp_path: Path) -> None:
    """
    Verify 2026 German Financial Model across all 4 scenarios, +/- 20% monotonic sensitivities,
    and multi-sheet `openpyxl` Excel workbook export.
    """
    model = PVFinancialModel(
        FinancialAssumptions2026(plant_capacity_mwp=10.0, specific_yield_kwh_per_kwp=1065.0)
    )
    scenarios = model.run_all_base_scenarios()
    assert len(scenarios) == 4

    for sc in scenarios:
        assert sc.total_capex_eur >= 6_000_000.0
        assert 40.0 <= sc.lcoe_eur_per_mwh <= 95.0
        assert 3.0 <= sc.irr_pct <= 14.0
        assert len(sc.cashflow_df) == 26  # Year 0 .. Year 25

    # Sensitivity directional checks (+/- 20%)
    sens = model.run_sensitivity_analysis(revenue_scheme="PPA", with_bess=False)
    ow = sens["one_way"]

    cap_low = float(ow[(ow["parameter"] == "CAPEX") & (ow["variation_pct"] == -20)]["irr_pct"].iloc[0])
    cap_high = float(ow[(ow["parameter"] == "CAPEX") & (ow["variation_pct"] == 20)]["irr_pct"].iloc[0])
    assert cap_low > cap_high  # Lower CAPEX -> Higher IRR

    pr_low = float(ow[(ow["parameter"] == "Electricity Price") & (ow["variation_pct"] == -20)]["npv_eur"].iloc[0])
    pr_high = float(ow[(ow["parameter"] == "Electricity Price") & (ow["variation_pct"] == 20)]["npv_eur"].iloc[0])
    assert pr_high > pr_low  # Higher PPA price -> Higher NPV

    # Verify formatted openpyxl workbook export
    exporter = FinancialExcelExporter(outputs_dir=tmp_path)
    xlsx_path = exporter.export_workbook(model=model, scenarios=scenarios)
    assert xlsx_path.exists()
    assert xlsx_path.stat().st_size > 15_000

    wb = openpyxl.load_workbook(xlsx_path)
    expected_tabs = {
        "Executive_Summary",
        "Assumptions_2026",
        "Sensitivity_Analysis",
        "CF_EEG_PV_ONLY",
        "CF_EEG_BESS",
        "CF_PPA_PV_ONLY",
        "CF_PPA_BESS",
    }
    assert expected_tabs.issubset(set(wb.sheetnames))

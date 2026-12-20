"""
Phase 4 Master Facade: Coordinates PVGIS/pvlib Yield Simulation & 2026 Financial Excel Modeling.
Zentrale Orchestrierungsklasse für Phase 4 (Ertragssimulation & Projektfinanzierungs-Modell).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.config import DATA_PROCESSED_DIR, OUTPUTS_DIR, PLANT_DESIGN, STUDY_AREA
from src.energy.yield_simulator import (
    PVGISTMYClient,
    PVLibYieldSimulator,
    Phase4YieldResult,
)
from src.finance.excel_exporter import FinancialExcelExporter
from src.finance.financial_model import (
    FinancialAssumptions2026,
    PVFinancialModel,
    ScenarioFinancialResult,
)

logger = logging.getLogger(__name__)


@dataclass
class Phase4Bundle:
    """Combined Phase 4 Yield & Financial Model deliverables."""

    yield_result: Phase4YieldResult
    scenarios: List[ScenarioFinancialResult]
    excel_path: Path


class EnergyAndFinancePipeline:
    """
    Executes Phase 4 end-to-end:
    1. Fetches Nordhausen TMY from PVGIS API (or cache/synthetic fallback)
    2. Simulates South Optimal (32°) vs. East-West (12° Bifacial) in `pvlib` -> exports CSVs
    3. Feeds simulated South Optimal P50 specific yield directly into the 2026 Financial Model
    4. Evaluates EEG Tender vs. Corporate PPA (with & without BESS) + +/- 20% sensitivities
    5. Exports the formatted multi-sheet Excel workbook via `openpyxl`
    """

    def __init__(
        self,
        plant_capacity_mwp: float = PLANT_DESIGN.target_capacity_mwp,
        latitude: float = STUDY_AREA.center_lat,
        longitude: float = STUDY_AREA.center_lon,
        processed_dir: Path = DATA_PROCESSED_DIR,
        outputs_dir: Path = OUTPUTS_DIR,
        offline_mode: bool = False,
    ) -> None:
        self.plant_capacity_mwp = plant_capacity_mwp
        self.latitude = latitude
        self.longitude = longitude
        self.processed_dir = processed_dir
        self.outputs_dir = outputs_dir
        self.offline_mode = offline_mode

    def run(self, use_cached_tmy: bool = True) -> Phase4Bundle:
        logger.info("=" * 72)
        logger.info("PHASE 4: Running PVGIS/pvlib Yield Simulation & 2026 Financial Model")
        logger.info("=" * 72)

        # 1. Fetch Nordhausen TMY weather data
        tmy_client = PVGISTMYClient(
            latitude=self.latitude,
            longitude=self.longitude,
            processed_dir=self.processed_dir,
            offline_mode=self.offline_mode,
        )
        tmy_df, weather_src = tmy_client.fetch_tmy(use_cached=use_cached_tmy)

        # 2. Simulate South Optimal vs. East-West yield via pvlib
        simulator = PVLibYieldSimulator(
            plant_capacity_mwp=self.plant_capacity_mwp,
            latitude=self.latitude,
            longitude=self.longitude,
            outputs_dir=self.outputs_dir,
        )
        yield_res = simulator.simulate_comparison(tmy_df=tmy_df, weather_source=weather_src)

        # 3. Feed simulated South Optimal specific yield into 2026 Financial Model
        assumptions = FinancialAssumptions2026(
            plant_capacity_mwp=self.plant_capacity_mwp,
            specific_yield_kwh_per_kwp=yield_res.south_metrics.specific_yield_kwh_per_kwp,
        )
        fin_model = PVFinancialModel(assumptions=assumptions)
        scenarios = fin_model.run_all_base_scenarios()

        # 4. Export formatted multi-sheet Excel workbook
        exporter = FinancialExcelExporter(outputs_dir=self.outputs_dir)
        excel_path = exporter.export_workbook(
            model=fin_model,
            scenarios=scenarios,
            yield_result=yield_res,
        )

        logger.info("PHASE 4 COMPLETE: Yield CSVs and Financial Excel Dossier exported.")
        return Phase4Bundle(
            yield_result=yield_res,
            scenarios=scenarios,
            excel_path=excel_path,
        )

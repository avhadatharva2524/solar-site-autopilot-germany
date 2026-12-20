"""
Phase 4.1: PVGIS Typical Meteorological Year (TMY) Ingestion & `pvlib` Yield Simulation.
Phase 4.1: PVGIS-TMY-Wetterdatenabruf & Ertragssimulation (Süd-Aufständerung vs. Ost-West).

INTERVIEW CONTEXT / SOLARTECHNISCHE BEGRÜNDUNG:
-----------------------------------------------
1. Why Typical Meteorological Year (TMY) from EU JRC PVGIS (SARAH-2 / SARAH-3)?
   - EN: A single calendar year can deviate by +/- 8-12% from long-term solar irradiation due to
     weather anomalies. PVGIS constructs an 8,760-hour TMY from >= 15 years of geostationary
     satellite & ERA5 reanalysis data (selecting representative months via Finkelstein-Schafer
     statistics), providing a bankable P50 baseline for preliminary yield assessments.
   - DE: Ein einzelnes Kalenderjahr schwankt meteorologisch um bis zu +/- 10 %. Ein TMY-Datensatz
     des EU JRC PVGIS bildet aus langjährigen Satellitenzeitreihen (SARAH/ERA5) ein statistisch
     repräsentatives P50-Referenzjahr (8.760 Stunden) für die Ertragsprognose.

2. South-Facing Optimal Tilt (~32°) vs. East-West Ground-Mounted (12° Butterfly / A-Frame):
   - EN:
     * South-Facing (180° azimuth, 32° optimal tilt): Maximizes specific energy yield per installed
       kilowatt-peak (~1,050-1,110 kWh/kWp/yr in Nordhausen) and benefits from higher rear-side
       bifacial ground-reflected irradiance (~5% gain over grass albedo 0.22), but exhibits a sharp
       midday power spike (cannibalizing EPEX Spot capture prices) and lower GCR (~0.45).
     * East-West (50% 90° East / 50% 270° West, 12° low-profile tilt): Reduces specific yield by
       ~9-12% (~940-985 kWh/kWp/yr) due to lower winter solar incidence at 51.5°N, BUT boosts land
       utilization (GCR ~0.72 -> +45% MWp/ha) and broadens generation into morning/evening high-price
       hours, improving the Solar Market Value Factor ("Marktwertfaktor Solar") for Corporate PPAs!
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import pvlib
from pvlib.iotools import get_pvgis_tmy
from pvlib.location import Location
from pvlib.modelchain import ModelChain
from pvlib.pvsystem import Array, FixedMount, PVSystem
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS

from src.config import DATA_PROCESSED_DIR, OUTPUTS_DIR, STUDY_AREA

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConfigurationYieldMetrics:
    """Annual and performance metrics for a simulated PV mounting configuration."""

    config_id: str
    config_label: str
    tilt_deg: float
    azimuth_desc: str
    dc_capacity_mwp: float
    ac_capacity_mw: float
    dc_ac_ratio: float
    bifacial_gain_pct: float
    annual_dc_energy_mwh: float
    annual_ac_energy_mwh: float
    specific_yield_kwh_per_kwp: float
    performance_ratio_pct: float
    capacity_factor_pct: float
    peak_ac_power_mw: float
    morning_evening_share_pct: float  # Share of energy generated before 10:00 or after 15:00 UTC+1


@dataclass
class Phase4YieldResult:
    """Container holding hourly/monthly comparisons and summary metrics for South vs. East-West."""

    weather_source: str
    annual_ghi_kwh_m2: float
    mean_temp_c: float
    south_metrics: ConfigurationYieldMetrics
    east_west_metrics: ConfigurationYieldMetrics
    monthly_comparison_df: pd.DataFrame
    summary_comparison_df: pd.DataFrame
    monthly_csv_path: Path
    summary_csv_path: Path


class PVGISTMYClient:
    """
    Fetches 8,760-hour Typical Meteorological Year (TMY) weather data for Landkreis Nordhausen
    from the free EU JRC PVGIS API, with local CSV caching and deterministic synthetic fallback.
    """

    def __init__(
        self,
        latitude: float = STUDY_AREA.center_lat,
        longitude: float = STUDY_AREA.center_lon,
        processed_dir: Path = DATA_PROCESSED_DIR,
        offline_mode: bool = False,
    ) -> None:
        self.latitude = latitude
        self.longitude = longitude
        self.processed_dir = processed_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.cache_csv_path = self.processed_dir / "pvgis_tmy_nordhausen_hourly.csv"
        self.offline_mode = offline_mode

    def fetch_tmy(self, use_cached: bool = True) -> Tuple[pd.DataFrame, str]:
        """
        Return an 8,760-row hourly DataFrame with standardized pvlib columns:
        `ghi`, `dni`, `dhi`, `temp_air`, `wind_speed` indexed by a UTC hourly DatetimeIndex.
        """
        if use_cached and self.cache_csv_path.exists():
            cached_df = pd.read_csv(self.cache_csv_path, index_col=0, parse_dates=True)
            if len(cached_df) == 8760 and {"ghi", "dni", "dhi", "temp_air", "wind_speed"}.issubset(
                cached_df.columns
            ):
                src_tag = str(cached_df.attrs.get("source", "CACHED_PVGIS_TMY"))
                if "source_tag" in cached_df.columns:
                    src_tag = str(cached_df["source_tag"].iloc[0])
                logger.info("Loaded cached Nordhausen TMY dataset (%s) from %s", src_tag, self.cache_csv_path.name)
                return cached_df, src_tag

        if not self.offline_mode:
            for pvgis_base in (
                "https://re.jrc.ec.europa.eu/api/v5_2/",
                "https://re.jrc.ec.europa.eu/api/v5_3/",
                "https://re.jrc.ec.europa.eu/api/",
            ):
                try:
                    pvgis_out = get_pvgis_tmy(
                        latitude=self.latitude,
                        longitude=self.longitude,
                        outputformat="json",
                        usehorizon=True,
                        map_variables=True,
                        url=pvgis_base,
                        timeout=20,
                        coerce_year=2025,  # Non-leap 8,760-hour reference year
                    )
                    tmy_df = pvgis_out[0].copy()
                    required = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]
                    if all(c in tmy_df.columns for c in required) and len(tmy_df) == 8760:
                        tmy_df = tmy_df[required].copy()
                        tmy_df["source_tag"] = "LIVE_PVGIS_API"
                        tmy_df.to_csv(self.cache_csv_path)
                        ghi_yr = float(tmy_df["ghi"].sum() / 1000.0)
                        logger.info(
                            "Live PVGIS TMY fetched for Nordhausen (%.3f°N, %.3f°E): GHI = %.1f kWh/m²/yr",
                            self.latitude,
                            self.longitude,
                            ghi_yr,
                        )
                        return tmy_df, "LIVE_PVGIS_API"
                except Exception as exc:
                    logger.warning("PVGIS TMY attempt failed on %s: %s", pvgis_base, exc)

        # Deterministic physically calibrated Nordhausen TMY fallback (GHI ~ 1,085 kWh/m²/yr)
        logger.info("Using calibrated synthetic Nordhausen 8,760-hour TMY weather fallback.")
        synth_df = self._generate_synthetic_nordhausen_tmy()
        if not self.cache_csv_path.exists():
            synth_df.to_csv(self.cache_csv_path)
        return synth_df, "SYNTHETIC_TMY_FALLBACK"

    def _generate_synthetic_nordhausen_tmy(self) -> pd.DataFrame:
        """
        Generate a physically consistent 8,760-hour TMY for Nordhausen (51.505°N, 10.791°E)
        using `pvlib` Ineichen clear-sky irradiance modulated by realistic Central German cloud
        transmittance (calibrating annual GHI to ~1,085 kWh/m²/yr and mean temp to ~9.4°C).
        """
        times = pd.date_range("2025-01-01 00:30:00+00:00", periods=8760, freq="1h")
        loc = Location(
            latitude=self.latitude,
            longitude=self.longitude,
            tz="UTC",
            altitude=195.0,
            name="Nordhausen",
        )
        cs = loc.get_clearsky(times, model="ineichen")
        solpos = loc.get_solarposition(times)

        rng = np.random.default_rng(51505)
        doy = times.day_of_year.to_numpy(dtype=float)
        hour = times.hour.to_numpy(dtype=float)

        # Synoptic multi-day cloud cover autocorrelation typical for Thuringia
        raw_noise = rng.normal(0.0, 1.0, size=8760)
        smooth_weather = np.convolve(raw_noise, np.ones(18) / 18.0, mode="same")
        seasonal_clearness = 0.62 + 0.14 * np.cos(2.0 * np.pi * (doy - 185.0) / 365.0)
        kt = np.clip(seasonal_clearness + 0.16 * smooth_weather, 0.18, 0.96)

        ghi_raw = cs["ghi"].to_numpy() * kt
        # Calibrate exact annual GHI to 1,085 kWh/m²/yr (DWD / PVGIS long-term Nordhausen mean)
        scale = (1085.0 * 1000.0) / max(float(np.sum(ghi_raw)), 1.0)
        ghi = np.clip(ghi_raw * scale, 0.0, 1020.0)

        # Erbs decomposition from GHI + solar zenith into physically consistent DNI & DHI!
        erbs = pvlib.irradiance.erbs(
            ghi=pd.Series(ghi, index=times),
            zenith=solpos["zenith"],
            datetime_or_doy=times,
        )
        dni = erbs["dni"].fillna(0.0).clip(0.0, 980.0).to_numpy()
        dhi = erbs["dhi"].fillna(0.0).clip(0.0, 500.0).to_numpy()

        # Ambient air temperature (°C): Nordhausen annual mean ~9.4°C (Jan ~0.5°C, Jul ~18.8°C)
        seasonal_temp = 9.4 - 9.2 * np.cos(2.0 * np.pi * (doy - 20.0) / 365.0)
        diurnal_temp = 3.8 * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0) * kt
        temp_air = seasonal_temp + diurnal_temp + rng.normal(0.0, 1.2, size=8760)

        # 10m -> 2m wind speed (m/s): mean ~2.8 m/s in Goldene Aue
        wind_speed = np.clip(2.8 + 1.1 * np.abs(smooth_weather) + rng.normal(0.0, 0.5, size=8760), 0.3, 12.0)

        df = pd.DataFrame(
            {
                "ghi": np.round(ghi, 2),
                "dni": np.round(dni, 2),
                "dhi": np.round(dhi, 2),
                "temp_air": np.round(temp_air, 2),
                "wind_speed": np.round(wind_speed, 2),
                "source_tag": "SYNTHETIC_TMY_FALLBACK",
            },
            index=times,
        )
        return df


class PVLibYieldSimulator:
    """
    Simulates 8,760-hour AC yield using `pvlib.modelchain.ModelChain` comparing:
    1. South-Facing Optimal Tilt (`32°` tilt, `180°` South azimuth, N-Type Bifacial)
    2. East-West Ground-Mounted (`12°` tilt, 50% `90°` East + 50% `270°` West, Butterfly/Dome)
    """

    # Note: `ModelChain.with_pvwatts` natively applies PVWatts system losses (~14.08%: soiling,
    # shading, mismatch, wiring, connections, LID, availability), so no extra multiplier is applied
    # to avoid double-counting balance-of-system losses.
    SYSTEM_LOSS_FACTOR: float = 1.000
    SOUTH_BIFACIAL_GAIN: float = 0.052  # +5.2% rear-side albedo gain on elevated 2P South rack
    EW_BIFACIAL_GAIN: float = 0.022     # +2.2% rear-side gain on low-clearance A-frame East-West dome

    def __init__(
        self,
        plant_capacity_mwp: float = 10.0,
        latitude: float = STUDY_AREA.center_lat,
        longitude: float = STUDY_AREA.center_lon,
        altitude_m: float = 196.0,
        outputs_dir: Path = OUTPUTS_DIR,
    ) -> None:
        self.plant_capacity_mwp = plant_capacity_mwp
        self.location = Location(
            latitude=latitude,
            longitude=longitude,
            tz="UTC",
            altitude=altitude_m,
            name="Landkreis Nordhausen (Site #1)",
        )
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.temp_params = TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"]

    def simulate_comparison(
        self,
        tmy_df: pd.DataFrame,
        weather_source: str,
    ) -> Phase4YieldResult:
        """
        Run full 8,760-hour `pvlib` simulations for South Optimal vs. East-West and export CSVs.
        """
        weather = tmy_df[["ghi", "dni", "dhi", "temp_air", "wind_speed"]].copy()
        annual_ghi = round(float(weather["ghi"].sum() / 1000.0), 1)
        mean_temp = round(float(weather["temp_air"].mean()), 2)

        # 1. Simulate South-Facing Optimal Tilt (32° South, DC/AC = 1.12)
        south_hourly, south_metrics = self._run_south_optimal(weather)

        # 2. Simulate East-West Ground-Mounted Dome (12° Tilt, 90°/270° Azimuth, DC/AC = 1.20)
        ew_hourly, ew_metrics = self._run_east_west(weather)

        # 3. Build Monthly & Hourly-Aggregated Comparison DataFrame for CSV & Streamlit Charts
        month_names = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ]
        south_m = south_hourly.groupby(south_hourly.index.month).agg(
            south_ac_mwh=("ac_mw", "sum"),
            south_poa_kwh_m2=("poa_wm2", lambda s: float(s.sum()) / 1000.0),
        )
        ew_m = ew_hourly.groupby(ew_hourly.index.month).agg(
            east_west_ac_mwh=("ac_mw", "sum"),
            east_west_poa_kwh_m2=("poa_wm2", lambda s: float(s.sum()) / 1000.0),
        )
        ghi_m = weather.groupby(weather.index.month).agg(
            ghi_kwh_m2=("ghi", lambda s: float(s.sum()) / 1000.0),
            mean_temp_c=("temp_air", "mean"),
        )

        monthly_df = pd.DataFrame(
            {
                "month_num": range(1, 13),
                "month": month_names,
                "ghi_kwh_m2": ghi_m["ghi_kwh_m2"].round(1).values,
                "mean_temp_c": ghi_m["mean_temp_c"].round(1).values,
                "south_poa_kwh_m2": south_m["south_poa_kwh_m2"].round(1).values,
                "south_ac_mwh": south_m["south_ac_mwh"].round(2).values,
                "south_specific_kwh_kwp": (
                    south_m["south_ac_mwh"].values / self.plant_capacity_mwp
                ).round(1),
                "east_west_poa_kwh_m2": ew_m["east_west_poa_kwh_m2"].round(1).values,
                "east_west_ac_mwh": ew_m["east_west_ac_mwh"].round(2).values,
                "east_west_specific_kwh_kwp": (
                    ew_m["east_west_ac_mwh"].values / self.plant_capacity_mwp
                ).round(1),
            }
        )

        summary_df = pd.DataFrame([south_metrics.__dict__, ew_metrics.__dict__])

        monthly_csv_path = self.outputs_dir / "yield_comparison_monthly_nordhausen.csv"
        summary_csv_path = self.outputs_dir / "yield_comparison_summary_nordhausen.csv"
        monthly_df.to_csv(monthly_csv_path, index=False)
        summary_df.to_csv(summary_csv_path, index=False)

        # Also save average diurnal hourly profiles (24 rows x 2 seasons) for Phase 5 UI charts!
        diurnal_df = self._build_diurnal_profile_csv(south_hourly, ew_hourly)
        diurnal_df.to_csv(self.outputs_dir / "yield_diurnal_profiles_nordhausen.csv", index=False)

        logger.info(
            "Yield simulation complete (%s, GHI=%.1f kWh/m²): South Optimal = %.1f kWh/kWp (PR %.1f%%) "
            "vs. East-West = %.1f kWh/kWp (PR %.1f%%).",
            weather_source,
            annual_ghi,
            south_metrics.specific_yield_kwh_per_kwp,
            south_metrics.performance_ratio_pct,
            ew_metrics.specific_yield_kwh_per_kwp,
            ew_metrics.performance_ratio_pct,
        )

        return Phase4YieldResult(
            weather_source=weather_source,
            annual_ghi_kwh_m2=annual_ghi,
            mean_temp_c=mean_temp,
            south_metrics=south_metrics,
            east_west_metrics=ew_metrics,
            monthly_comparison_df=monthly_df,
            summary_comparison_df=summary_df,
            monthly_csv_path=monthly_csv_path,
            summary_csv_path=summary_csv_path,
        )

    def _run_south_optimal(
        self, weather: pd.DataFrame
    ) -> Tuple[pd.DataFrame, ConfigurationYieldMetrics]:
        tilt_deg = 32.0
        dc_w = self.plant_capacity_mwp * 1_000_000.0
        dc_ac_ratio = 1.12
        ac_limit_w = dc_w / dc_ac_ratio

        # Effective bifacial front+rear STC rating fed into PVWatts DC model (-0.30%/°C N-Type TOPCon)
        eff_dc_w = dc_w * (1.0 + self.SOUTH_BIFACIAL_GAIN)
        array = Array(
            mount=FixedMount(surface_tilt=tilt_deg, surface_azimuth=180.0),
            albedo=0.22,
            module_parameters={"pdc0": eff_dc_w, "gamma_pdc": -0.0030},
            temperature_model_parameters=self.temp_params,
            name="South_32deg",
        )
        system = PVSystem(
            arrays=[array],
            inverter_parameters={"pdc0": ac_limit_w / 0.985, "eta_inv_nom": 0.985},
            name="Nordhausen_South_Optimal",
        )
        mc = ModelChain.with_pvwatts(system, self.location)
        mc.run_model(weather)

        poa_wm2 = mc.results.total_irrad["poa_global"].fillna(0.0).clip(lower=0.0)
        dc_mw = (mc.results.dc.fillna(0.0).clip(lower=0.0) / 1_000_000.0) * self.SYSTEM_LOSS_FACTOR
        ac_mw = (
            (mc.results.ac.fillna(0.0).clip(lower=0.0) / 1_000_000.0) * self.SYSTEM_LOSS_FACTOR
        ).clip(upper=ac_limit_w / 1_000_000.0)

        hourly = pd.DataFrame({"poa_wm2": poa_wm2, "dc_mw": dc_mw, "ac_mw": ac_mw}, index=weather.index)
        metrics = self._summarize_hourly(
            hourly=hourly,
            config_id="SOUTH_OPT_32",
            config_label="South-Facing (Optimal Tilt 32°)",
            tilt_deg=tilt_deg,
            azimuth_desc="180° (Due South)",
            ac_capacity_mw=round(ac_limit_w / 1_000_000.0, 2),
            dc_ac_ratio=dc_ac_ratio,
            bifacial_gain_pct=round(self.SOUTH_BIFACIAL_GAIN * 100.0, 1),
        )
        return hourly, metrics

    def _run_east_west(
        self, weather: pd.DataFrame
    ) -> Tuple[pd.DataFrame, ConfigurationYieldMetrics]:
        tilt_deg = 12.0
        dc_w = self.plant_capacity_mwp * 1_000_000.0
        dc_ac_ratio = 1.20
        ac_limit_w = dc_w / dc_ac_ratio

        half_eff_dc_w = 0.5 * dc_w * (1.0 + self.EW_BIFACIAL_GAIN)
        east_array = Array(
            mount=FixedMount(surface_tilt=tilt_deg, surface_azimuth=90.0),
            albedo=0.22,
            module_parameters={"pdc0": half_eff_dc_w, "gamma_pdc": -0.0030},
            temperature_model_parameters=self.temp_params,
            name="East_12deg",
        )
        west_array = Array(
            mount=FixedMount(surface_tilt=tilt_deg, surface_azimuth=270.0),
            albedo=0.22,
            module_parameters={"pdc0": half_eff_dc_w, "gamma_pdc": -0.0030},
            temperature_model_parameters=self.temp_params,
            name="West_12deg",
        )
        system = PVSystem(
            arrays=[east_array, west_array],
            inverter_parameters={"pdc0": ac_limit_w / 0.985, "eta_inv_nom": 0.985},
            name="Nordhausen_East_West_Bifacial",
        )
        mc = ModelChain.with_pvwatts(system, self.location)
        mc.run_model(weather)

        poa_east = mc.results.total_irrad[0]["poa_global"].fillna(0.0).clip(lower=0.0)
        poa_west = mc.results.total_irrad[1]["poa_global"].fillna(0.0).clip(lower=0.0)
        poa_mean_wm2 = 0.5 * (poa_east + poa_west)

        dc_total_w = (
            mc.results.dc[0].fillna(0.0).clip(lower=0.0)
            + mc.results.dc[1].fillna(0.0).clip(lower=0.0)
        )
        dc_mw = (dc_total_w / 1_000_000.0) * self.SYSTEM_LOSS_FACTOR
        ac_mw = (
            (mc.results.ac.fillna(0.0).clip(lower=0.0) / 1_000_000.0) * self.SYSTEM_LOSS_FACTOR
        ).clip(upper=ac_limit_w / 1_000_000.0)

        hourly = pd.DataFrame(
            {"poa_wm2": poa_mean_wm2, "dc_mw": dc_mw, "ac_mw": ac_mw}, index=weather.index
        )
        metrics = self._summarize_hourly(
            hourly=hourly,
            config_id="EAST_WEST_12",
            config_label="East-West Ground Dome (12° Tilt, Bifacial)",
            tilt_deg=tilt_deg,
            azimuth_desc="90° East (50%) / 270° West (50%)",
            ac_capacity_mw=round(ac_limit_w / 1_000_000.0, 2),
            dc_ac_ratio=dc_ac_ratio,
            bifacial_gain_pct=round(self.EW_BIFACIAL_GAIN * 100.0, 1),
        )
        return hourly, metrics

    def _summarize_hourly(
        self,
        hourly: pd.DataFrame,
        config_id: str,
        config_label: str,
        tilt_deg: float,
        azimuth_desc: str,
        ac_capacity_mw: float,
        dc_ac_ratio: float,
        bifacial_gain_pct: float,
    ) -> ConfigurationYieldMetrics:
        annual_dc_mwh = float(hourly["dc_mw"].sum())
        annual_ac_mwh = float(hourly["ac_mw"].sum())
        annual_poa_kwh_m2 = float(hourly["poa_wm2"].sum() / 1000.0)
        spec_yield = annual_ac_mwh / self.plant_capacity_mwp  # MWh/MWp == kWh/kWp

        # IEC 61724 Performance Ratio: PR = Specific_Yield (kWh/kWp) / Front_POA_Irradiation (kWh/m²)
        pr_pct = (spec_yield / max(annual_poa_kwh_m2, 1.0)) * 100.0
        cf_pct = (annual_ac_mwh / (self.plant_capacity_mwp * 8760.0)) * 100.0

        # Morning/Evening Shoulder Share (CET = UTC+1: local hours < 10:00 or >= 15:00)
        cet_hour = (hourly.index.hour + 1) % 24
        shoulder_mask = (cet_hour < 10) | (cet_hour >= 15)
        shoulder_share_pct = (
            float(hourly.loc[shoulder_mask, "ac_mw"].sum()) / max(annual_ac_mwh, 1.0)
        ) * 100.0

        return ConfigurationYieldMetrics(
            config_id=config_id,
            config_label=config_label,
            tilt_deg=tilt_deg,
            azimuth_desc=azimuth_desc,
            dc_capacity_mwp=round(self.plant_capacity_mwp, 2),
            ac_capacity_mw=ac_capacity_mw,
            dc_ac_ratio=dc_ac_ratio,
            bifacial_gain_pct=bifacial_gain_pct,
            annual_dc_energy_mwh=round(annual_dc_mwh, 1),
            annual_ac_energy_mwh=round(annual_ac_mwh, 1),
            specific_yield_kwh_per_kwp=round(spec_yield, 1),
            performance_ratio_pct=round(pr_pct, 2),
            capacity_factor_pct=round(cf_pct, 2),
            peak_ac_power_mw=round(float(hourly["ac_mw"].max()), 2),
            morning_evening_share_pct=round(shoulder_share_pct, 1),
        )

    @staticmethod
    def _build_diurnal_profile_csv(
        south_hourly: pd.DataFrame, ew_hourly: pd.DataFrame
    ) -> pd.DataFrame:
        """Compute average 24-hour CET diurnal output curves (Summer May-Aug vs. Annual Mean)."""
        cet_hour = (south_hourly.index.hour + 1) % 24
        is_summer = south_hourly.index.month.isin([5, 6, 7, 8])

        rows = []
        for h in range(24):
            h_mask = cet_hour == h
            rows.append(
                {
                    "hour_cet": h,
                    "south_annual_mean_mw": round(float(south_hourly.loc[h_mask, "ac_mw"].mean()), 3),
                    "east_west_annual_mean_mw": round(float(ew_hourly.loc[h_mask, "ac_mw"].mean()), 3),
                    "south_summer_mean_mw": round(float(south_hourly.loc[h_mask & is_summer, "ac_mw"].mean()), 3),
                    "east_west_summer_mean_mw": round(float(ew_hourly.loc[h_mask & is_summer, "ac_mw"].mean()), 3),
                }
            )
        return pd.DataFrame(rows)

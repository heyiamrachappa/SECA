"""
Live Transformer-Stress Cockpit & Energy-Flow Fallback Utilities.
Simulates 24-hour grid stress under EV charging, rooftop solar generation,
and demand-response peak-shaving scenarios using precomputed SECA outputs.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


def simulate_grid_stress_metrics(
    overview: Dict[str, Any],
    df_hourly: Optional[pd.DataFrame],
    df_future_forecast: Optional[pd.DataFrame] = None,
    anomaly_summary: Optional[Dict[str, Any]] = None,
    ev_adoption_pct: float = 15.0,
    solar_offset_pct: float = 10.0,
    peak_shaving_pct: float = 10.0,
    transformer_headroom_pct: float = 20.0,
) -> Dict[str, Any]:
    """
    Computes simulated 24-hour load curve and real-time transformer stress KPIs
    from baseline/forecast telemetry and interactive DER/load sliders.
    """
    hours = np.arange(24)

    # Prefer 24-hour ML forecast curve when available, else scale diurnal hourly profile
    if df_future_forecast is not None and not df_future_forecast.empty and "forecast_random_forest" in df_future_forecast.columns:
        fc = df_future_forecast.copy()
        fc["hour"] = pd.to_datetime(fc["timestamp"]).dt.hour
        base_series = (
            fc.groupby("hour")["forecast_random_forest"]
            .mean()
            .reindex(hours)
            .ffill()
            .bfill()
            .fillna(1.0)
            .values.astype(float)
        )
        curve_source = "24-Hour ML Forecast (Random Forest)"
    elif df_hourly is not None and not df_hourly.empty:
        col = "total_kwh" if "total_kwh" in df_hourly.columns else "avg_kwh"
        base_series = (
            df_hourly.groupby("hour")[col]
            .mean()
            .reindex(hours)
            .ffill()
            .bfill()
            .fillna(1.0)
            .values.astype(float)
        )
        curve_source = "Historical Diurnal Profile"
    else:
        base_series = np.ones(24, dtype=float)
        curve_source = "Flat Baseline"

    baseline_peak = max(float(np.max(base_series)), 1e-6)
    baseline_mean = max(float(np.mean(base_series)), 1e-6)
    rated_capacity = baseline_peak * (1.0 + float(transformer_headroom_pct) / 100.0)

    # Behavioral temporal weights across 24 hours:
    # EV charging peaks during 18:00-23:00 evening arrival
    ev_profile = np.exp(-((hours - 20.0) ** 2) / 8.0)
    ev_profile = ev_profile / max(float(np.max(ev_profile)), 1e-6)

    # Solar PV generation peaks around 12:00-14:00 (zero at night)
    solar_sin = np.maximum(0.0, np.sin(np.pi * (hours - 7) / 11.0))
    solar_profile = np.where((hours >= 7) & (hours <= 18), solar_sin ** 1.4, 0.0)

    # Peak shaving targets evening peak (17:00-22:00) and shifts 45% to overnight valley (01:00-05:00)
    peak_mask = ((hours >= 17) & (hours <= 22)).astype(float)
    offpeak_mask = ((hours >= 1) & (hours <= 5)).astype(float)

    ev_addition = base_series * (float(ev_adoption_pct) / 100.0) * 0.65 * ev_profile
    solar_reduction = base_series * (float(solar_offset_pct) / 100.0) * 0.85 * solar_profile
    shaved_amount = base_series * (float(peak_shaving_pct) / 100.0) * peak_mask
    total_shaved = float(np.sum(shaved_amount))
    shifted_valley_add = (total_shaved * 0.45 / max(float(np.sum(offpeak_mask)), 1.0)) * offpeak_mask

    simulated_series = np.maximum(
        0.01,
        base_series + ev_addition - solar_reduction - shaved_amount + shifted_valley_add,
    )

    sim_peak = float(np.max(simulated_series))
    sim_mean = max(float(np.mean(simulated_series)), 1e-6)

    baseline_load_pct = (baseline_peak / rated_capacity) * 100.0
    sim_load_pct = (sim_peak / rated_capacity) * 100.0

    baseline_par = baseline_peak / baseline_mean
    sim_par = sim_peak / sim_mean

    if anomaly_summary and anomaly_summary.get("total_records_analyzed", 0) > 0:
        base_anom_per_1k = (
            float(anomaly_summary.get("total_anomalies", 0))
            / float(anomaly_summary["total_records_analyzed"])
        ) * 1000.0
    else:
        base_anom_per_1k = 0.0

    # Stress amplification factor when simulated transformer load crosses 90%
    overload_multiplier = 1.0 + max(0.0, (sim_load_pct - 90.0) / 100.0) * 1.5
    sim_anom_per_1k = base_anom_per_1k * overload_multiplier

    sim_df = pd.DataFrame({
        "hour": hours,
        "baseline_kwh": np.round(base_series, 4),
        "simulated_kwh": np.round(simulated_series, 4),
        "rated_capacity_kwh": np.round(np.full(24, rated_capacity), 4),
    })

    return {
        "curve_source": curve_source,
        "sim_df": sim_df,
        "rated_capacity_kwh": round(rated_capacity, 3),
        "baseline_peak_kwh": round(baseline_peak, 3),
        "simulated_peak_kwh": round(sim_peak, 3),
        "baseline_transformer_load_pct": round(baseline_load_pct, 1),
        "transformer_load_pct": round(sim_load_pct, 1),
        "baseline_peak_to_avg": round(baseline_par, 2),
        "peak_to_avg_ratio": round(sim_par, 2),
        "baseline_anomalies_per_1k": round(base_anom_per_1k, 2),
        "anomalies_per_1k": round(sim_anom_per_1k, 2),
    }


def build_energy_flow_fallback_pandas(
    hh_summary_df: Optional[pd.DataFrame],
    df_hourly: Optional[pd.DataFrame],
    anomaly_summary: Optional[Dict[str, Any]] = None,
) -> Optional[pd.DataFrame]:
    """
    Constructs an approximate Tariff -> Time Band -> Consumption Tier flow table
    in Pandas when energy_flow_sankey.csv is not yet present on disk.
    """
    if hh_summary_df is None or hh_summary_df.empty or df_hourly is None or df_hourly.empty:
        return None

    tariff_totals = hh_summary_df.groupby("tariff_type", as_index=False)["total_kwh"].sum()
    grand_tar = max(float(tariff_totals["total_kwh"].sum()), 1e-6)
    tariff_totals["share"] = tariff_totals["total_kwh"] / grand_tar

    hr = df_hourly.copy()
    hr["time_band"] = np.where(
        (hr["hour"] >= 17) & (hr["hour"] <= 22),
        "Peak (17:00-22:59)",
        np.where(
            (hr["hour"] >= 7) & (hr["hour"] < 17),
            "Shoulder (07:00-16:59)",
            "Off-Peak (23:00-06:59)",
        ),
    )
    band_totals = hr.groupby("time_band", as_index=False)["total_kwh"].sum()
    band_grand = max(float(band_totals["total_kwh"].sum()), 1e-6)
    band_totals["band_share"] = band_totals["total_kwh"] / band_grand

    anom_rate = (
        float(anomaly_summary.get("anomaly_rate_pct", 2.0)) / 100.0
        if anomaly_summary
        else 0.02
    )
    anom_rate = min(max(anom_rate, 0.005), 0.25)
    tier_weights = {
        "Low": 0.20 * (1.0 - anom_rate),
        "Medium": 0.45 * (1.0 - anom_rate),
        "High": 0.35 * (1.0 - anom_rate),
        "Anomalous": anom_rate,
    }

    rows = []
    for _, t_row in tariff_totals.iterrows():
        t_raw = str(t_row["tariff_type"])
        t_label = "dToU (Dynamic)" if t_raw.lower() == "tou" else ("Std (Flat Rate)" if t_raw.lower() == "std" else t_raw)
        for _, b_row in band_totals.iterrows():
            band_kwh = float(t_row["total_kwh"]) * float(b_row["band_share"])
            for tier_name, w in tier_weights.items():
                rows.append({
                    "tariff_type": t_label,
                    "time_band": b_row["time_band"],
                    "consumption_tier": tier_name,
                    "total_kwh": round(band_kwh * w, 2),
                    "reading_count": 1,
                })
    return pd.DataFrame(rows)

"""
Unit tests for Phase 8: Interactive Dashboard and Visualization Components.
Tests data loading from cache, chart generation, and data formatting.
"""

import pandas as pd
import numpy as np
import pytest
import plotly.graph_objects as go
import pydeck as pdk
from src.utils.config import get_project_root
from src.analytics.spatial_mapping import assign_london_zones_pandas, build_zone_hourly_fallback_pandas
from src.analytics.fingerprints import build_household_constellation_df
from src.analytics.cockpit import simulate_grid_stress_metrics, build_energy_flow_fallback_pandas
from dashboard.app import load_dashboard_data
from dashboard.components.charts import (
    create_hourly_profile_chart,
    create_daily_trend_chart,
    create_weekday_weekend_chart,
    create_future_forecast_chart,
    create_anomaly_scatter_chart,
    create_anomaly_hourly_dist_chart,
    create_3d_energy_terrain_chart,
    create_grid_pulse_timelapse_chart,
    prepare_london_hour_snapshot,
    create_london_grid_pydeck_map,
    create_zone_stress_bar_chart,
    create_calendar_heatmap_chart,
    create_polar_clock_chart,
    create_household_constellation_chart,
    create_energy_flow_sankey_chart,
    create_stress_gauge_chart,
    create_cockpit_simulation_curve_chart,
)


def test_load_dashboard_data():
    """Verify that cached data loader successfully retrieves analytical tables."""
    data = load_dashboard_data(sample_mode=True)
    assert data is not None
    assert "overview" in data
    assert "hourly" in data
    assert "daily" in data
    assert "daily_hourly" in data
    assert "forecast_comp" in data
    assert "anomalies" in data

    assert data["overview"]["total_readings"] > 0
    assert len(data["hourly"]) == 24
    assert data["daily_hourly"] is not None and len(data["daily_hourly"]) > 0


def test_chart_builders():
    """Verify that Plotly chart builders return valid Figure objects."""
    data = load_dashboard_data(sample_mode=True)

    fig_hourly = create_hourly_profile_chart(data["hourly"])
    assert isinstance(fig_hourly, go.Figure)

    fig_daily = create_daily_trend_chart(data["daily"])
    assert isinstance(fig_daily, go.Figure)

    fig_wday = create_weekday_weekend_chart(data["weekday_weekend"])
    assert isinstance(fig_wday, go.Figure)

    if data["forecast_future"] is not None:
        fig_future = create_future_forecast_chart(data["forecast_future"])
        assert isinstance(fig_future, go.Figure)

    fig_terrain, resolved_gran = create_3d_energy_terrain_chart(
        data["daily_hourly"], df_anomalies=data["anomalies"]
    )
    assert isinstance(fig_terrain, go.Figure)
    assert resolved_gran in {"Daily", "Weekly", "Monthly"}
    assert any(trace.type == "surface" for trace in fig_terrain.data)

    fig_timelapse, _ = create_grid_pulse_timelapse_chart(
        data["daily_hourly"], df_anomalies=data["anomalies"]
    )
    assert isinstance(fig_timelapse, go.Figure)
    assert len(fig_timelapse.frames) >= 1


def test_grid_pulse_charts_and_edge_cases():
    """Verify Grid Pulse 3D terrain & time-lapse charts across sample, multi-year, and 1-day edge cases."""
    sample_csv = get_project_root() / "dataset/sample/london_smartmeter_sample.csv"
    df_raw = pd.read_csv(sample_csv)
    df_raw["consumption_kwh"] = pd.to_numeric(df_raw["KWH/hh (per half hour) "], errors="coerce").fillna(0.0)
    df_raw["ts"] = pd.to_datetime(df_raw["DateTime"])
    df_raw["date"] = df_raw["ts"].dt.strftime("%Y-%m-%d")
    df_raw["year"] = df_raw["ts"].dt.year
    df_raw["month"] = df_raw["ts"].dt.month
    df_raw["week_of_year"] = df_raw["ts"].dt.isocalendar().week.astype(int)
    df_raw["hour"] = df_raw["ts"].dt.hour

    df_matrix = (
        df_raw.groupby(["date", "year", "month", "week_of_year", "hour"], as_index=False)
        .agg(
            total_kwh=("consumption_kwh", "sum"),
            avg_kwh=("consumption_kwh", "mean"),
            max_kwh=("consumption_kwh", "max"),
        )
    )
    df_anom = pd.DataFrame({
        "timestamp": [df_raw["ts"].iloc[10], df_raw["ts"].iloc[100]],
        "consumption_kwh": [2.5, 0.0],
        "anomaly_score": [0.85, 0.72],
    })

    # 1. Sample 30-day dataset (Auto -> Weekly)
    fig_terrain, gran = create_3d_energy_terrain_chart(df_matrix, df_anomalies=df_anom, granularity="Auto")
    assert isinstance(fig_terrain, go.Figure)
    assert gran == "Weekly"
    assert any(t.type == "surface" for t in fig_terrain.data)
    assert any(t.type == "scatter3d" for t in fig_terrain.data)

    fig_pulse, pulse_gran = create_grid_pulse_timelapse_chart(df_matrix, df_anomalies=df_anom, granularity="Daily")
    assert isinstance(fig_pulse, go.Figure)
    assert pulse_gran == "Daily"
    assert len(fig_pulse.frames) == df_matrix["date"].nunique()

    # 2. Multi-year synthetic (> 6 months -> Auto -> Monthly, > 90 daily frames capped at 90)
    dates_long = pd.date_range("2012-01-01", periods=220 * 24, freq="1h")
    df_long = pd.DataFrame({
        "date": dates_long.strftime("%Y-%m-%d"),
        "year": dates_long.year,
        "month": dates_long.month,
        "week_of_year": dates_long.isocalendar().week.astype(int),
        "hour": dates_long.hour,
        "avg_kwh": 0.3 + 0.2 * np.sin(2 * np.pi * dates_long.hour / 24.0),
        "total_kwh": 300.0 + 150.0 * np.sin(2 * np.pi * dates_long.hour / 24.0),
        "max_kwh": 1.2,
    })
    fig_long, gran_long = create_3d_energy_terrain_chart(df_long, granularity="Auto", metric_col="total_kwh")
    assert gran_long == "Monthly"
    assert any(t.type == "surface" for t in fig_long.data)

    fig_long_daily, _ = create_grid_pulse_timelapse_chart(df_long, granularity="Daily")
    assert len(fig_long_daily.frames) == 90

    # 3. Single-day edge case (go.Surface needs >= 2 Y rows handled gracefully)
    df_one_day = df_matrix[df_matrix["date"] == df_matrix["date"].iloc[0]]
    fig_one, gran_one = create_3d_energy_terrain_chart(df_one_day, granularity="Auto")
    assert gran_one == "Daily"
    assert fig_one.data[0].z.shape == (2, 24)


def test_london_3d_grid_map_and_spatial_mapping():
    """Verify ACORN & proxy spatial mapping, 24h elevation scaling, PyDeck layers, and stress pulses."""
    # 1. ACORN metadata mapping + proxy fallback
    meta_df = pd.DataFrame({
        "LCLid": ["MAC000001", "MAC000002"],
        "Acorn": ["ACORN-A", "ACORN-P"],
        "Acorn_grouped": ["Affluent", "Adversity"],
    })
    zone_map = assign_london_zones_pandas(["MAC000001", "MAC000002", "MAC000003"], metadata_df=meta_df)
    assert len(zone_map) == 3
    row_a = zone_map[zone_map["household_id"] == "MAC000001"].iloc[0]
    row_fallback = zone_map[zone_map["household_id"] == "MAC000003"].iloc[0]
    assert row_a["spatial_source"] == "acorn_metadata"
    assert row_a["borough"] == "Westminster"
    assert row_fallback["spatial_source"] == "deterministic_district_proxy"

    # 2. Fallback zone-hourly build from sample CSV
    sample_csv = get_project_root() / "dataset/sample/london_smartmeter_sample.csv"
    df_raw = pd.read_csv(sample_csv)
    df_raw["consumption_kwh"] = pd.to_numeric(df_raw["KWH/hh (per half hour) "], errors="coerce").fillna(0.0)
    df_raw["hour"] = pd.to_datetime(df_raw["DateTime"]).dt.hour
    hh_hourly = (
        df_raw.groupby(["LCLid", "hour"], as_index=False)["consumption_kwh"]
        .agg(avg_kwh="mean", total_kwh="sum")
        .rename(columns={"LCLid": "household_id"})
    )
    zone_hourly = build_zone_hourly_fallback_pandas(hh_hourly, None)
    assert zone_hourly is not None and not zone_hourly.empty
    assert set(zone_hourly["hour"].unique()) == set(range(24))

    # 3. Hour snapshot + PyDeck Deck + stress pulse layer
    df_anom = pd.DataFrame({
        "household_id": ["MAC000001", "MAC000001", "MAC000002"],
        "hour": [19, 19, 19],
        "anomaly_score": [0.91, 0.85, 0.45],
    })
    snap_evening = prepare_london_hour_snapshot(
        zone_hourly,
        selected_hour=19,
        df_anomalies=df_anom,
        df_hh_zone_map=zone_map,
        metric_col="avg_kwh",
        stress_threshold_pct=1.0,
    )
    snap_night = prepare_london_hour_snapshot(
        zone_hourly,
        selected_hour=3,
        df_anomalies=df_anom,
        df_hh_zone_map=zone_map,
        metric_col="avg_kwh",
    )
    assert snap_evening["elevation_meters"].max() > snap_night["elevation_meters"].max()
    assert any(snap_evening["stress_level"] == "CRITICAL")

    deck = create_london_grid_pydeck_map(snap_evening, selected_hour=19)
    assert isinstance(deck, pdk.Deck)
    layer_types = [layer.type for layer in deck.layers]
    assert "ColumnLayer" in layer_types
    assert "ScatterplotLayer" in layer_types

    fig_bar = create_zone_stress_bar_chart(snap_evening, selected_hour=19)
    assert isinstance(fig_bar, go.Figure)


def test_visual_energy_fingerprints_charts():
    """Verify Multi-Year Calendar Heatmap, 24h Polar Clock, and 2D/3D Household Constellation."""
    # 1. Multi-Year Calendar Heatmap (Nov 2011 - Feb 2014 style multi-year grid)
    dates = pd.date_range("2011-11-15", "2014-02-15", freq="D")
    rng = np.random.default_rng(42)
    df_daily = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "day_name": dates.day_name(),
        "peak_half_hour_kwh": 0.8 + 0.5 * np.cos(2 * np.pi * dates.dayofyear / 365.0) + rng.uniform(0, 0.4, len(dates)),
        "total_kwh": 500 + 200 * np.cos(2 * np.pi * dates.dayofyear / 365.0),
        "avg_kwh": 0.25 + 0.1 * np.cos(2 * np.pi * dates.dayofyear / 365.0),
        "active_households": 150,
    })
    fig_cal_all = create_calendar_heatmap_chart(df_daily, metric_col="peak_half_hour_kwh", selected_year="All Years")
    assert isinstance(fig_cal_all, go.Figure)
    assert len(fig_cal_all.data) == 4  # 2011, 2012, 2013, 2014

    fig_cal_2013 = create_calendar_heatmap_chart(df_daily, metric_col="total_kwh", selected_year="2013")
    assert isinstance(fig_cal_2013, go.Figure)
    assert len(fig_cal_2013.data) == 1

    # 2. 24-Hour Radial Polar Clock
    hours = np.arange(24)
    df_winter = pd.DataFrame({"hour": hours, "avg_kwh": 0.35 + 0.25 * np.sin(np.pi * (hours - 6) / 12.0) ** 2})
    df_summer = pd.DataFrame({"hour": hours, "avg_kwh": 0.20 + 0.15 * np.sin(np.pi * (hours - 6) / 12.0) ** 2})
    fig_polar = create_polar_clock_chart({"Winter": df_winter, "Summer": df_summer}, title="Winter vs Summer")
    assert isinstance(fig_polar, go.Figure)
    assert len(fig_polar.data) == 2
    assert len(fig_polar.data[0].r) == 25  # Closed 24h loop

    # 3. Household Constellation (from sample CSV -> PCA + KMeans + 2D/3D charts + 1-meter edge case)
    sample_csv = get_project_root() / "dataset/sample/london_smartmeter_sample.csv"
    df_raw = pd.read_csv(sample_csv)
    df_raw["consumption_kwh"] = pd.to_numeric(df_raw["KWH/hh (per half hour) "], errors="coerce").fillna(0.0)
    df_raw["hour"] = pd.to_datetime(df_raw["DateTime"]).dt.hour

    hh_summary = (
        df_raw.groupby(["LCLid", "stdorToU"], as_index=False)["consumption_kwh"]
        .agg(total_kwh="sum", avg_kwh="mean", max_kwh="max")
        .rename(columns={"LCLid": "household_id", "stdorToU": "tariff_type"})
    )
    hh_hourly = (
        df_raw.groupby(["LCLid", "hour"], as_index=False)["consumption_kwh"]
        .agg(avg_kwh="mean", total_kwh="sum")
        .rename(columns={"LCLid": "household_id"})
    )

    df_const = build_household_constellation_df(hh_summary, hh_hourly)
    assert len(df_const) == 25
    assert {"pca_1", "pca_2", "pca_3", "cluster_label", "is_extreme_consumer"}.issubset(df_const.columns)

    df_anom = pd.DataFrame({"household_id": [df_const["household_id"].iloc[0]], "consumption_kwh": [3.5], "anomaly_score": [0.9]})
    fig_2d = create_household_constellation_chart(df_const, df_anomalies=df_anom, color_by="cluster_label", is_3d=False)
    assert isinstance(fig_2d, go.Figure)
    assert any(t.type == "scatter" for t in fig_2d.data)

    fig_3d = create_household_constellation_chart(df_const, df_anomalies=df_anom, color_by="anomaly_count", is_3d=True)
    assert isinstance(fig_3d, go.Figure)
    assert any(t.type == "scatter3d" for t in fig_3d.data)

    # Single-household edge case
    df_single = build_household_constellation_df(hh_summary.head(1), hh_hourly[hh_hourly["household_id"] == hh_summary["household_id"].iloc[0]])
    assert len(df_single) == 1
    assert df_single["cluster_label"].iloc[0] == "Single Meter"


def test_energy_flow_sankey_and_stress_cockpit():
    """Verify Energy-Flow Sankey, EV/Solar/Peak-Shaving simulator, and neon gauge charts."""
    hours = np.arange(24)
    df_hourly = pd.DataFrame({
        "hour": hours,
        "avg_kwh": 0.25 + 0.2 * np.exp(-((hours - 19.5) ** 2) / 6.0),
        "total_kwh": 100.0 + 80.0 * np.exp(-((hours - 19.5) ** 2) / 6.0),
    })
    hh_summary = pd.DataFrame({
        "household_id": ["MAC001", "MAC002"],
        "tariff_type": ["Std", "ToU"],
        "total_kwh": [2500.0, 1200.0],
    })
    anom_summary = {"total_anomalies": 2747, "total_records_analyzed": 100000, "anomaly_rate_pct": 2.75}

    # 1. Energy-Flow Sankey
    df_flow = build_energy_flow_fallback_pandas(hh_summary, df_hourly, anom_summary)
    assert df_flow is not None and not df_flow.empty
    assert set(df_flow["tariff_type"].unique()) == {"Std (Flat Rate)", "dToU (Dynamic)"}
    fig_sankey = create_energy_flow_sankey_chart(df_flow)
    assert isinstance(fig_sankey, go.Figure)
    assert fig_sankey.data[0].type == "sankey"
    assert len(fig_sankey.data[0].link.value) > 0

    # 2. Transformer Stress Simulation (EV surge increases load vs peak-shaving reduces load)
    future_fc = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01 00:00:00", periods=24, freq="1h").strftime("%Y-%m-%d %H:%M:%S"),
        "forecast_random_forest": df_hourly["total_kwh"].values,
    })
    sim_high_ev = simulate_grid_stress_metrics(
        overview={},
        df_hourly=df_hourly,
        df_future_forecast=future_fc,
        anomaly_summary=anom_summary,
        ev_adoption_pct=80.0,
        solar_offset_pct=0.0,
        peak_shaving_pct=0.0,
        transformer_headroom_pct=20.0,
    )
    sim_shaved = simulate_grid_stress_metrics(
        overview={},
        df_hourly=df_hourly,
        df_future_forecast=future_fc,
        anomaly_summary=anom_summary,
        ev_adoption_pct=0.0,
        solar_offset_pct=25.0,
        peak_shaving_pct=30.0,
        transformer_headroom_pct=20.0,
    )
    assert sim_high_ev["transformer_load_pct"] > sim_shaved["transformer_load_pct"]
    assert sim_high_ev["peak_to_avg_ratio"] > sim_shaved["peak_to_avg_ratio"]
    assert sim_high_ev["anomalies_per_1k"] >= sim_shaved["anomalies_per_1k"]

    fig_gauge = create_stress_gauge_chart(
        "Transformer Load %",
        value=sim_high_ev["transformer_load_pct"],
        reference=sim_high_ev["baseline_transformer_load_pct"],
    )
    assert isinstance(fig_gauge, go.Figure)
    assert fig_gauge.data[0].type == "indicator"

    fig_curve = create_cockpit_simulation_curve_chart(sim_high_ev["sim_df"], sim_high_ev["curve_source"])
    assert isinstance(fig_curve, go.Figure)
    assert len(fig_curve.data) == 3


def test_anomaly_scatter_handles_negative_scores():
    """Ensure negative -decision_function scores from Z-score-only anomalies do not crash Plotly marker size."""
    df_anom = pd.DataFrame({
        "household_id": ["MAC001", "MAC002", "MAC003"],
        "timestamp": ["2013-01-01 01:00:00", "2013-01-01 19:00:00", "2013-01-01 20:00:00"],
        "consumption_kwh": [0.0, 2.5, 3.1],
        "anomaly_category": ["LOW_CONSUMPTION", "HIGH_CONSUMPTION", "HIGH_CONSUMPTION"],
        "anomaly_score": [-0.0578, -0.0045, 0.142],
        "z_score": [-3.4, 3.2, 4.5],
    })
    fig_anom = create_anomaly_scatter_chart(df_anom)
    assert isinstance(fig_anom, go.Figure)

    df_dist = pd.DataFrame({"hour": [1, 19, 20], "HIGH_CONSUMPTION": [0, 1, 1]})
    fig_dist = create_anomaly_hourly_dist_chart(df_dist)
    assert isinstance(fig_dist, go.Figure)

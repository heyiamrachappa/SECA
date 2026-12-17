"""
Local Pandas/PyArrow Execution Engine for Windows Environments without Hadoop winutils.
Executes preprocessing, all 14+ analytical summaries (including Grid Pulse, London 3D Map,
Visual Intelligence, and Energy-Flow Sankey), and delegates ML forecasting & anomaly detection
to DemandForecaster and AnomalyDetector.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

from src.utils.config import load_config, get_project_root
from src.utils.logger import get_logger
from src.analytics.spatial_mapping import find_household_metadata_csv, assign_london_zones_pandas
from src.analytics.fingerprints import build_household_constellation_df
from src.forecasting.demand_forecaster import run_forecasting
from src.anomaly_detection.detector import run_anomaly_detection

logger = get_logger("LocalPipeline")


def run_local_preprocessing(sample_mode: bool = True, input_path: Optional[str] = None) -> Tuple[Path, Dict[str, Any]]:
    """Cleans raw/sample CSVs via Pandas/PyArrow and writes Snappy Parquet."""
    root = get_project_root()
    config = load_config()
    prep_cfg = config.get("preprocessing", {})
    min_kwh = float(prep_cfg.get("min_valid_kwh_half_hour", 0.0))
    max_kwh = float(prep_cfg.get("max_valid_kwh_half_hour", 25.0))
    null_rep = float(prep_cfg.get("null_replacement", 0.0))

    if input_path:
        target_dir = Path(input_path) if Path(input_path).is_absolute() else root / input_path
    elif sample_mode:
        target_dir = root / config["paths"]["sample_data_dir"]
    else:
        target_dir = root / config["paths"]["raw_data_dir"]

    csv_files = [target_dir] if target_dir.is_file() else sorted(target_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {target_dir}")

    logger.info(f"[Local Mode] Loading {len(csv_files)} CSV file(s) from {target_dir}...")
    df = pd.concat((pd.read_csv(f, dtype=str) for f in csv_files), ignore_index=True)
    initial_count = len(df)
    df.columns = [c.strip() for c in df.columns]

    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ["lclid", "household_id", "householdid"]:
            col_map[c] = "household_id"
        elif cl in ["stdortou", "tariff", "tarifftype"]:
            col_map[c] = "tariff_type"
        elif cl in ["datetime", "timestamp", "tstp", "date_time"]:
            col_map[c] = "raw_timestamp"
        elif any(k in cl for k in ["kwh", "energy", "consumption"]):
            col_map[c] = "raw_consumption"
    df = df.rename(columns=col_map)
    if "tariff_type" not in df.columns:
        df["tariff_type"] = "Std"

    raw_cons = df["raw_consumption"].astype(str).str.strip()
    is_null = raw_cons.isna() | raw_cons.str.lower().isin(["", "null", "nan", "na", "none"])
    df["consumption_kwh"] = np.where(is_null, null_rep, pd.to_numeric(raw_cons, errors="coerce"))
    df = df[
        df["consumption_kwh"].notna()
        & (df["consumption_kwh"] >= min_kwh)
        & (df["consumption_kwh"] <= max_kwh)
    ].copy()

    df["timestamp"] = pd.to_datetime(df["raw_timestamp"].astype(str).str.strip(), errors="coerce")
    df = df[df["timestamp"].notna()].drop_duplicates(subset=["household_id", "timestamp"]).copy()

    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["year"] = df["timestamp"].dt.year.astype(int)
    df["month"] = df["timestamp"].dt.month.astype(int)
    df["day"] = df["timestamp"].dt.day.astype(int)
    df["hour"] = df["timestamp"].dt.hour.astype(int)
    df["minute"] = df["timestamp"].dt.minute.astype(int)
    df["week_of_year"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = ((df["timestamp"].dt.dayofweek + 1) % 7 + 1).astype(int)
    df["day_name"] = df["timestamp"].dt.day_name()
    df["is_weekend"] = df["day_of_week"].isin([1, 7]).astype(int)
    df["consumption_kwh"] = df["consumption_kwh"].astype(float)

    clean_cols = [
        "household_id", "tariff_type", "timestamp", "date", "year", "month", "day",
        "hour", "minute", "week_of_year", "day_of_week", "day_name", "is_weekend", "consumption_kwh",
    ]
    df_clean = df[clean_cols].reset_index(drop=True)

    proc_dir = root / config["paths"]["processed_data_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)
    parquet_name = "sample_cleaned_energy_data.parquet" if sample_mode else "cleaned_energy_data.parquet"
    parquet_path = proc_dir / parquet_name
    df_clean.to_parquet(parquet_path, compression="snappy", index=False)

    final_count = len(df_clean)
    metrics = {
        "initial_records": initial_count,
        "final_clean_records": final_count,
        "dropped_or_deduped_records": initial_count - final_count,
        "retention_rate_pct": round((final_count / initial_count * 100.0) if initial_count > 0 else 0.0, 3),
        "max_consumption_kwh": max_kwh,
        "min_consumption_kwh": min_kwh,
    }
    logger.info(f"[Local Mode] Parquet saved at {parquet_path} ({final_count:,}/{initial_count:,} retained)")
    return parquet_path, metrics


def run_local_analytics(sample_mode: bool = True) -> Dict[str, Any]:
    """Computes all core + visual feature analytical summaries from cleaned Parquet."""
    root = get_project_root()
    config = load_config()
    proc_dir = root / config["paths"]["processed_data_dir"]
    parquet_path = proc_dir / ("sample_cleaned_energy_data.parquet" if sample_mode else "cleaned_energy_data.parquet")
    if not parquet_path.exists():
        raise FileNotFoundError(f"Cleaned Parquet not found at {parquet_path}")

    df_clean = pd.read_parquet(parquet_path)
    out_dir = proc_dir / ("sample_analytics_summary" if sample_mode else "analytics_summary")
    out_dir.mkdir(parents=True, exist_ok=True)

    peak_idx = df_clean["consumption_kwh"].idxmax()
    peak_row = df_clean.loc[peak_idx]
    overview = {
        "total_readings": int(len(df_clean)),
        "unique_households": int(df_clean["household_id"].nunique()),
        "total_consumption_kwh": round(float(df_clean["consumption_kwh"].sum()), 2),
        "avg_consumption_kwh": round(float(df_clean["consumption_kwh"].mean()), 4),
        "min_consumption_kwh": round(float(df_clean["consumption_kwh"].min()), 4),
        "max_consumption_kwh": round(float(df_clean["consumption_kwh"].max()), 4),
        "date_start": str(df_clean["timestamp"].min()),
        "date_end": str(df_clean["timestamp"].max()),
        "peak_reading": {
            "household_id": str(peak_row["household_id"]),
            "timestamp": str(peak_row["timestamp"]),
            "kwh": round(float(peak_row["consumption_kwh"]), 4),
        },
    }
    with open(out_dir / "overview_metrics.json", "w", encoding="utf-8") as f:
        json.dump(overview, f, indent=2)

    df_clean.groupby("hour", as_index=False)["consumption_kwh"].agg(
        avg_kwh="mean", total_kwh="sum", min_kwh="min", max_kwh="max", std_kwh="std"
    ).sort_values("hour").to_csv(out_dir / "hourly_consumption.csv", index=False)

    df_clean.groupby(["date", "day_name", "is_weekend"], as_index=False).agg(
        total_kwh=("consumption_kwh", "sum"),
        avg_kwh=("consumption_kwh", "mean"),
        peak_half_hour_kwh=("consumption_kwh", "max"),
        active_households=("household_id", "nunique"),
    ).sort_values("date").to_csv(out_dir / "daily_consumption.csv", index=False)

    df_clean.groupby(["year", "week_of_year"], as_index=False).agg(
        total_kwh=("consumption_kwh", "sum"),
        avg_kwh=("consumption_kwh", "mean"),
        active_households=("household_id", "nunique"),
    ).sort_values(["year", "week_of_year"]).to_csv(out_dir / "weekly_consumption.csv", index=False)

    df_clean.groupby(["year", "month"], as_index=False).agg(
        total_kwh=("consumption_kwh", "sum"),
        avg_kwh=("consumption_kwh", "mean"),
        peak_kwh=("consumption_kwh", "max"),
        active_households=("household_id", "nunique"),
    ).sort_values(["year", "month"]).to_csv(out_dir / "monthly_consumption.csv", index=False)

    wday = df_clean.copy()
    wday["day_type"] = np.where(wday["is_weekend"] == 1, "Weekend", "Weekday")
    wday.groupby(["day_type", "hour"], as_index=False)["consumption_kwh"].agg(
        avg_kwh="mean", total_kwh="sum", std_kwh="std"
    ).sort_values(["day_type", "hour"]).to_csv(out_dir / "weekday_vs_weekend.csv", index=False)

    df_clean.groupby(["timestamp", "hour", "day_name"], as_index=False).agg(
        grid_total_kwh=("consumption_kwh", "sum"),
        grid_avg_kwh=("consumption_kwh", "mean"),
        reporting_households=("household_id", "nunique"),
    ).sort_values("grid_total_kwh", ascending=False).head(50).to_csv(
        out_dir / "peak_demand_periods.csv", index=False
    )

    hh_summary = (
        df_clean.groupby(["household_id", "tariff_type"], as_index=False)["consumption_kwh"]
        .agg(total_kwh="sum", avg_kwh="mean", min_kwh="min", max_kwh="max", std_kwh="std", reading_count="count")
        .sort_values("total_kwh", ascending=False)
    )
    hh_summary.head(500).to_csv(out_dir / "household_summary.csv", index=False)

    hh_hourly = (
        df_clean.groupby(["household_id", "hour"], as_index=False)["consumption_kwh"]
        .agg(avg_kwh="mean", total_kwh="sum")
        .sort_values(["household_id", "hour"])
    )
    top_50_ids = set(hh_summary.head(50)["household_id"].tolist())
    hh_hourly[hh_hourly["household_id"].isin(top_50_ids)].to_csv(
        out_dir / "household_hourly_profile.csv", index=False
    )

    # Feature 1: Daily-Hourly Terrain Matrix
    df_clean.groupby(
        ["date", "year", "month", "week_of_year", "day_name", "is_weekend", "hour"], as_index=False
    ).agg(
        total_kwh=("consumption_kwh", "sum"),
        avg_kwh=("consumption_kwh", "mean"),
        max_kwh=("consumption_kwh", "max"),
        active_households=("household_id", "nunique"),
    ).sort_values(["date", "hour"]).to_csv(out_dir / "daily_hourly_matrix.csv", index=False)

    # Feature 2: London Zone Hourly Grid
    meta_path = find_household_metadata_csv()
    meta_df = pd.read_csv(meta_path) if meta_path else None
    hh_zone_pdf = assign_london_zones_pandas(df_clean["household_id"].unique().tolist(), metadata_df=meta_df)
    hh_zone_pdf.to_csv(out_dir / "household_zone_map.csv", index=False)
    df_zoned = pd.merge(df_clean, hh_zone_pdf, on="household_id", how="left")
    df_zoned.groupby(
        ["zone_id", "borough", "subregion", "acorn_group", "lat", "lon", "spatial_source", "hour"],
        as_index=False,
    ).agg(
        avg_kwh=("consumption_kwh", "mean"),
        total_kwh=("consumption_kwh", "sum"),
        max_kwh=("consumption_kwh", "max"),
        household_count=("household_id", "nunique"),
        reading_count=("consumption_kwh", "count"),
    ).sort_values(["hour", "zone_id"]).to_csv(out_dir / "london_zone_hourly.csv", index=False)

    # Feature 3: Seasonal Hourly & Household PCA Constellation
    seas = df_clean.copy()
    seas["season"] = seas["month"].map({
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    })
    seas.groupby(["season", "hour"], as_index=False)["consumption_kwh"].agg(
        avg_kwh="mean", total_kwh="sum", std_kwh="std"
    ).sort_values(["season", "hour"]).to_csv(out_dir / "seasonal_hourly_profile.csv", index=False)

    build_household_constellation_df(hh_summary, hh_hourly).to_csv(
        out_dir / "household_constellation.csv", index=False
    )

    # Feature 4: Energy-Flow Sankey
    q33, q75, q97 = [float(x) for x in df_clean["consumption_kwh"].quantile([0.33, 0.75, 0.97]).values]
    if q97 <= q75:
        q97 = q75 + 0.01
    flow = df_clean.copy()
    flow["tariff_flow_label"] = np.where(
        flow["tariff_type"].str.lower() == "tou",
        "dToU (Dynamic)",
        np.where(flow["tariff_type"].str.lower() == "std", "Std (Flat Rate)", flow["tariff_type"]),
    )
    flow["time_band"] = np.where(
        (flow["hour"] >= 17) & (flow["hour"] <= 22),
        "Peak (17:00-22:59)",
        np.where((flow["hour"] >= 7) & (flow["hour"] < 17), "Shoulder (07:00-16:59)", "Off-Peak (23:00-06:59)"),
    )
    flow["consumption_tier"] = np.where(
        flow["consumption_kwh"] > q97,
        "Anomalous",
        np.where(
            flow["consumption_kwh"] > q75,
            "High",
            np.where(flow["consumption_kwh"] > q33, "Medium", "Low"),
        ),
    )
    flow.groupby(["tariff_flow_label", "time_band", "consumption_tier"], as_index=False).agg(
        total_kwh=("consumption_kwh", "sum"),
        avg_kwh=("consumption_kwh", "mean"),
        reading_count=("consumption_kwh", "count"),
    ).rename(columns={"tariff_flow_label": "tariff_type"}).to_csv(
        out_dir / "energy_flow_sankey.csv", index=False
    )

    logger.info(f"[Local Mode] Analytics summaries saved to {out_dir}")
    return overview


def run_local_full_pipeline(sample_mode: bool = True) -> None:
    """Executes local preprocessing + analytics + ML forecasting + anomaly detection."""
    print("\n" + "=" * 70)
    print("⚡ SECA END-TO-END ANALYTICS & FORECASTING PIPELINE (LOCAL PYTHON ENGINE)")
    print(f"   Execution Mode: {'SAMPLE MODE (36K)' if sample_mode else 'FULL DATASET'}")
    print("=" * 70 + "\n")

    parquet_path, prep_metrics = run_local_preprocessing(sample_mode=sample_mode)
    overview = run_local_analytics(sample_mode=sample_mode)
    metrics = run_forecasting(sample_mode=sample_mode)
    anomaly_summary = run_anomaly_detection(sample_mode=sample_mode)

    print("\n" + "=" * 70)
    print("✅ SECA LOCAL PIPELINE EXECUTED SUCCESSFULLY")
    print(f"   Parquet File:             {parquet_path}")
    print(f"   Total Processed Readings: {overview['total_readings']:,} ({prep_metrics['retention_rate_pct']}%)")
    print(f"   Total Households:         {overview['unique_households']}")
    print(f"   Baseline Model (LR R²):   {metrics['linear_regression']['r2_score']:.4f}")
    print(f"   Comparison Model (RF R²): {metrics['random_forest']['r2_score']:.4f}")
    print(f"   Anomalies Flagged:        {anomaly_summary['total_anomalies']:,} ({anomaly_summary['anomaly_rate_pct']}%)")
    print("   To launch dashboard:      python main.py --phase dashboard")
    print("=" * 70 + "\n")

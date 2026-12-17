"""
Electricity Consumption Analytics and Spark SQL Aggregation Engine.
Executes 11 core analytical queries on cleaned Parquet telemetry
and exports compact, dashboard-ready analytical summaries.
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import pandas as pd
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

from src.utils.config import load_config, get_project_root
from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session
from src.analytics.spatial_mapping import (
    find_household_metadata_csv,
    assign_london_zones_pandas,
)
from src.analytics.fingerprints import build_household_constellation_df

logger = get_logger("ConsumptionAnalytics")


class ConsumptionAnalyticsEngine:
    """
    High-performance analytical engine powered by PySpark DataFrame API and Spark SQL.
    Computes grid-level and household-level temporal aggregations, peak demand indicators,
    and diurnal load shapes.
    """

    def __init__(self, spark: Optional[SparkSession] = None):
        self.spark = spark or get_spark_session(app_name="SECA_Analytics")
        self.config = load_config()

    def load_cleaned_data(self, sample_mode: bool = False, custom_parquet: Optional[str] = None) -> DataFrame:
        """Loads cleaned Parquet dataset into a Spark DataFrame."""
        root = get_project_root()
        proc_dir = root / self.config["paths"]["processed_data_dir"]

        if custom_parquet:
            parquet_path = Path(custom_parquet) if os.path.isabs(custom_parquet) else root / custom_parquet
        elif sample_mode:
            parquet_path = proc_dir / "sample_cleaned_energy_data.parquet"
        else:
            parquet_path = proc_dir / "cleaned_energy_data.parquet"

        if not parquet_path.exists():
            raise FileNotFoundError(f"Cleaned Parquet dataset not found at {parquet_path}. Run preprocessing first.")

        logger.info(f"Loading cleaned Parquet data from: {parquet_path}")
        df = self.spark.read.parquet(str(parquet_path))
        # Register temporary view for Spark SQL queries
        df.createOrReplaceTempView("smart_meter_readings")
        return df

    def compute_overview_metrics(self, df: DataFrame) -> Dict[str, Any]:
        """Query 1, 2, 3: Total, average, min, max consumption and scope metrics."""
        logger.info("Computing global consumption metrics...")
        agg_row = df.select(
            F.count("*").alias("total_readings"),
            F.countDistinct("household_id").alias("unique_households"),
            F.sum("consumption_kwh").alias("total_consumption_kwh"),
            F.avg("consumption_kwh").alias("avg_consumption_kwh"),
            F.min("consumption_kwh").alias("min_consumption_kwh"),
            F.max("consumption_kwh").alias("max_consumption_kwh"),
            F.min("timestamp").alias("min_timestamp"),
            F.max("timestamp").alias("max_timestamp")
        ).collect()[0]

        # Identify absolute peak demand record
        peak_row = df.orderBy(F.col("consumption_kwh").desc()).first()

        metrics = {
            "total_readings": int(agg_row["total_readings"]),
            "unique_households": int(agg_row["unique_households"]),
            "total_consumption_kwh": round(float(agg_row["total_consumption_kwh"] or 0), 2),
            "avg_consumption_kwh": round(float(agg_row["avg_consumption_kwh"] or 0), 4),
            "min_consumption_kwh": round(float(agg_row["min_consumption_kwh"] or 0), 4),
            "max_consumption_kwh": round(float(agg_row["max_consumption_kwh"] or 0), 4),
            "date_start": str(agg_row["min_timestamp"]),
            "date_end": str(agg_row["max_timestamp"]),
            "peak_reading": {
                "household_id": peak_row["household_id"] if peak_row else None,
                "timestamp": str(peak_row["timestamp"]) if peak_row else None,
                "kwh": round(float(peak_row["consumption_kwh"]), 4) if peak_row else None
            }
        }
        return metrics

    def compute_hourly_analytics(self, df: DataFrame) -> DataFrame:
        """Query 8: Hourly consumption profile across the 24-hour cycle."""
        logger.info("Computing diurnal hourly profile (Query 8)...")
        return (
            df.groupBy("hour")
            .agg(
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.sum("consumption_kwh").alias("total_kwh"),
                F.min("consumption_kwh").alias("min_kwh"),
                F.max("consumption_kwh").alias("max_kwh"),
                F.stddev("consumption_kwh").alias("std_kwh")
            )
            .orderBy("hour")
        )

    def compute_daily_analytics(self, df: DataFrame) -> DataFrame:
        """Query 5: Daily consumption trend over time."""
        logger.info("Computing daily consumption aggregations (Query 5)...")
        return (
            df.groupBy("date", "day_name", "is_weekend")
            .agg(
                F.sum("consumption_kwh").alias("total_kwh"),
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.max("consumption_kwh").alias("peak_half_hour_kwh"),
                F.countDistinct("household_id").alias("active_households")
            )
            .orderBy("date")
        )

    def compute_weekly_analytics(self, df: DataFrame) -> DataFrame:
        """Query 6: Weekly consumption patterns."""
        logger.info("Computing weekly aggregations (Query 6)...")
        return (
            df.groupBy("year", "week_of_year")
            .agg(
                F.sum("consumption_kwh").alias("total_kwh"),
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.countDistinct("household_id").alias("active_households")
            )
            .orderBy("year", "week_of_year")
        )

    def compute_monthly_analytics(self, df: DataFrame) -> DataFrame:
        """Query 7: Monthly consumption trends."""
        logger.info("Computing monthly aggregations (Query 7)...")
        return (
            df.groupBy("year", "month")
            .agg(
                F.sum("consumption_kwh").alias("total_kwh"),
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.max("consumption_kwh").alias("peak_kwh"),
                F.countDistinct("household_id").alias("active_households")
            )
            .orderBy("year", "month")
        )

    def compute_weekday_vs_weekend(self, df: DataFrame) -> DataFrame:
        """Query 9: Weekday versus Weekend hourly load comparison."""
        logger.info("Computing weekday vs weekend profiles (Query 9)...")
        return (
            df.withColumn(
                "day_type",
                F.when(F.col("is_weekend") == 1, F.lit("Weekend")).otherwise(F.lit("Weekday"))
            )
            .groupBy("day_type", "hour")
            .agg(
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.sum("consumption_kwh").alias("total_kwh"),
                F.stddev("consumption_kwh").alias("std_kwh")
            )
            .orderBy("day_type", "hour")
        )

    def compute_peak_demand_periods(self, df: DataFrame, top_n: int = 50) -> DataFrame:
        """Query 10: Identify absolute peak-demand intervals across the grid."""
        logger.info("Computing peak demand periods (Query 10)...")
        return (
            df.groupBy("timestamp", "hour", "day_name")
            .agg(
                F.sum("consumption_kwh").alias("grid_total_kwh"),
                F.avg("consumption_kwh").alias("grid_avg_kwh"),
                F.countDistinct("household_id").alias("reporting_households")
            )
            .orderBy(F.col("grid_total_kwh").desc())
            .limit(top_n)
        )

    def compute_daily_hourly_matrix(self, df: DataFrame) -> DataFrame:
        """Query 12 (Grid Pulse Terrain): Date x Hour load matrix for 3D surface and time-lapse replay."""
        logger.info("Computing daily-hourly terrain matrix (Grid Pulse)...")
        return (
            df.groupBy("date", "year", "month", "week_of_year", "day_name", "is_weekend", "hour")
            .agg(
                F.sum("consumption_kwh").alias("total_kwh"),
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.max("consumption_kwh").alias("max_kwh"),
                F.countDistinct("household_id").alias("active_households")
            )
            .orderBy("date", "hour")
        )

    def compute_household_analytics(self, df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        """Query 4 & 11: Household-wise consumption summaries and comparisons."""
        logger.info("Computing household-level aggregations and profiles (Query 4 & 11)...")
        hh_summary = (
            df.groupBy("household_id", "tariff_type")
            .agg(
                F.sum("consumption_kwh").alias("total_kwh"),
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.min("consumption_kwh").alias("min_kwh"),
                F.max("consumption_kwh").alias("max_kwh"),
                F.stddev("consumption_kwh").alias("std_kwh"),
                F.count("consumption_kwh").alias("reading_count")
            )
            .orderBy(F.col("total_kwh").desc())
        )

        hh_hourly = (
            df.groupBy("household_id", "hour")
            .agg(
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.sum("consumption_kwh").alias("total_kwh")
            )
            .orderBy("household_id", "hour")
        )

        return hh_summary, hh_hourly

    def compute_london_zone_hourly(self, df: DataFrame) -> Tuple[DataFrame, pd.DataFrame]:
        """
        Query 13 (3D London Grid Map): Aggregates hourly load by Greater London borough / ACORN group.
        Uses informations_households.csv when present, otherwise deterministic London district mapping.
        """
        logger.info("Computing London zone-level hourly grid aggregations...")
        distinct_hh = [r["household_id"] for r in df.select("household_id").distinct().collect()]
        meta_path = find_household_metadata_csv()
        meta_df = pd.read_csv(meta_path) if meta_path else None

        hh_zone_pdf = assign_london_zones_pandas(distinct_hh, metadata_df=meta_df)
        hh_zone_sdf = self.spark.createDataFrame(hh_zone_pdf)

        zone_hourly = (
            df.join(F.broadcast(hh_zone_sdf), on="household_id", how="left")
            .groupBy("zone_id", "borough", "subregion", "acorn_group", "lat", "lon", "spatial_source", "hour")
            .agg(
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.sum("consumption_kwh").alias("total_kwh"),
                F.max("consumption_kwh").alias("max_kwh"),
                F.countDistinct("household_id").alias("household_count"),
                F.count("consumption_kwh").alias("reading_count"),
            )
            .orderBy("hour", "zone_id")
        )
        return zone_hourly, hh_zone_pdf

    def compute_seasonal_hourly_profile(self, df: DataFrame) -> DataFrame:
        """
        Query 14 (Visual Intelligence Polar Clock): Aggregates 24-hour diurnal load
        across meteorological seasons (Winter, Spring, Summer, Autumn).
        """
        logger.info("Computing seasonal 24-hour diurnal profiles...")
        df_season = df.withColumn(
            "season",
            F.when(F.col("month").isin(12, 1, 2), F.lit("Winter"))
            .when(F.col("month").isin(3, 4, 5), F.lit("Spring"))
            .when(F.col("month").isin(6, 7, 8), F.lit("Summer"))
            .otherwise(F.lit("Autumn"))
        )
        return (
            df_season.groupBy("season", "hour")
            .agg(
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.sum("consumption_kwh").alias("total_kwh"),
                F.stddev("consumption_kwh").alias("std_kwh"),
            )
            .orderBy("season", "hour")
        )

    def compute_energy_flow_sankey(self, df: DataFrame) -> DataFrame:
        """
        Query 15 (Energy-Flow Sankey): Traces total grid kWh across
        Tariff Type -> Time-of-Day Band -> Consumption Tier.
        """
        logger.info("Computing Energy-Flow Sankey aggregation...")
        quantiles = df.approxQuantile("consumption_kwh", [0.33, 0.75, 0.97], 0.01)
        if len(quantiles) == 3:
            q33, q75, q97 = [float(q) for q in quantiles]
        else:
            q33, q75, q97 = 0.10, 0.35, 1.50

        # Ensure strict tier separation even on narrow distributions
        if q97 <= q75:
            q97 = q75 + 0.01

        df_classified = (
            df.withColumn(
                "tariff_flow_label",
                F.when(F.lower(F.col("tariff_type")) == "tou", F.lit("dToU (Dynamic)"))
                .when(F.lower(F.col("tariff_type")) == "std", F.lit("Std (Flat Rate)"))
                .otherwise(F.col("tariff_type")),
            )
            .withColumn(
                "time_band",
                F.when((F.col("hour") >= 17) & (F.col("hour") <= 22), F.lit("Peak (17:00-22:59)"))
                .when((F.col("hour") >= 7) & (F.col("hour") < 17), F.lit("Shoulder (07:00-16:59)"))
                .otherwise(F.lit("Off-Peak (23:00-06:59)")),
            )
            .withColumn(
                "consumption_tier",
                F.when(F.col("consumption_kwh") > F.lit(q97), F.lit("Anomalous"))
                .when(F.col("consumption_kwh") > F.lit(q75), F.lit("High"))
                .when(F.col("consumption_kwh") > F.lit(q33), F.lit("Medium"))
                .otherwise(F.lit("Low")),
            )
        )

        return (
            df_classified.groupBy(
                F.col("tariff_flow_label").alias("tariff_type"),
                F.col("time_band"),
                F.col("consumption_tier"),
            )
            .agg(
                F.sum("consumption_kwh").alias("total_kwh"),
                F.avg("consumption_kwh").alias("avg_kwh"),
                F.count("consumption_kwh").alias("reading_count"),
            )
            .orderBy("tariff_type", "time_band", "consumption_tier")
        )

    def export_dashboard_artifacts(
        self,
        df: DataFrame,
        output_dir: str = "dataset/processed/analytics_summary"
    ) -> Dict[str, Any]:
        """
        Executes all 11 analytical queries and exports compact CSV/JSON artifacts
        so the Streamlit dashboard loads instantly without repeated Spark scans.
        """
        root = get_project_root()
        target_dir = root / output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Generating and exporting analytical artifacts to: {target_dir}")

        # 1. Overview
        overview = self.compute_overview_metrics(df)
        with open(target_dir / "overview_metrics.json", "w", encoding="utf-8") as f:
            json.dump(overview, f, indent=2)

        # 2. Hourly Profile
        df_hourly = self.compute_hourly_analytics(df).toPandas()
        df_hourly.to_csv(target_dir / "hourly_consumption.csv", index=False)

        # 3. Daily Trend
        df_daily = self.compute_daily_analytics(df).toPandas()
        df_daily.to_csv(target_dir / "daily_consumption.csv", index=False)

        # 4. Weekly Trend
        df_weekly = self.compute_weekly_analytics(df).toPandas()
        df_weekly.to_csv(target_dir / "weekly_consumption.csv", index=False)

        # 5. Monthly Trend
        df_monthly = self.compute_monthly_analytics(df).toPandas()
        df_monthly.to_csv(target_dir / "monthly_consumption.csv", index=False)

        # 6. Weekday vs Weekend
        df_wday = self.compute_weekday_vs_weekend(df).toPandas()
        df_wday.to_csv(target_dir / "weekday_vs_weekend.csv", index=False)

        # 7. Peak Demand Periods
        df_peaks = self.compute_peak_demand_periods(df, top_n=50).toPandas()
        df_peaks.to_csv(target_dir / "peak_demand_periods.csv", index=False)

        # 8 & 9. Household Summary & Diurnal Profile
        hh_summary, hh_hourly = self.compute_household_analytics(df)
        # Limit household summary to top 500 households for lightweight dashboard rendering
        df_hh_summary = hh_summary.limit(500).toPandas()
        df_hh_summary.to_csv(target_dir / "household_summary.csv", index=False)

        # Limit household hourly profiles to top 50 households
        top_50_ids = [r["household_id"] for r in df_hh_summary.head(50).to_dict(orient="records")]
        df_hh_hourly = hh_hourly.filter(F.col("household_id").isin(top_50_ids)).toPandas()
        df_hh_hourly.to_csv(target_dir / "household_hourly_profile.csv", index=False)

        # 10. Daily-Hourly Terrain Matrix (Grid Pulse 3D & Time-Lapse)
        df_daily_hourly = self.compute_daily_hourly_matrix(df).toPandas()
        df_daily_hourly.to_csv(target_dir / "daily_hourly_matrix.csv", index=False)

        # 11. London Zone Hourly Grid & Household Zone Map (3D London Grid Map)
        zone_hourly_sdf, hh_zone_pdf = self.compute_london_zone_hourly(df)
        df_zone_hourly = zone_hourly_sdf.toPandas()
        df_zone_hourly.to_csv(target_dir / "london_zone_hourly.csv", index=False)
        hh_zone_pdf.to_csv(target_dir / "household_zone_map.csv", index=False)

        # 12 & 13. Seasonal Diurnal Profile & Household PCA Constellation (Visual Intelligence)
        df_seasonal = self.compute_seasonal_hourly_profile(df).toPandas()
        df_seasonal.to_csv(target_dir / "seasonal_hourly_profile.csv", index=False)

        df_all_hh_summary = hh_summary.toPandas()
        df_all_hh_hourly = hh_hourly.toPandas()
        df_constellation = build_household_constellation_df(df_all_hh_summary, df_all_hh_hourly)
        df_constellation.to_csv(target_dir / "household_constellation.csv", index=False)

        # 14. Energy-Flow Sankey Matrix (Energy Flow & Stress Cockpit)
        df_energy_flow = self.compute_energy_flow_sankey(df).toPandas()
        df_energy_flow.to_csv(target_dir / "energy_flow_sankey.csv", index=False)

        logger.info("All analytical summaries successfully exported for dashboard consumption.")
        return overview


def run_analytics(sample_mode: bool = False, custom_parquet: Optional[str] = None) -> Dict[str, Any]:
    """Helper orchestrator function for Phase 5 analytics."""
    spark = get_spark_session(app_name="SECA_Analytics")
    engine = ConsumptionAnalyticsEngine(spark=spark)

    df_clean = engine.load_cleaned_data(sample_mode=sample_mode, custom_parquet=custom_parquet)
    out_dir = "dataset/processed/sample_analytics_summary" if sample_mode else "dataset/processed/analytics_summary"
    overview = engine.export_dashboard_artifacts(df_clean, output_dir=out_dir)

    print("\n=== [SECA] CONSUMPTION ANALYTICS SUMMARY ===")
    print(f"Total Readings: {overview['total_readings']:,}")
    print(f"Total Households: {overview['unique_households']}")
    print(f"Total Consumption: {overview['total_consumption_kwh']:,} kWh")
    print(f"Average Consumption: {overview['avg_consumption_kwh']} kWh/half-hour")
    print(f"Time Horizon: {overview['date_start']} to {overview['date_end']}")
    print(f"Peak Half-Hour: {overview['peak_reading']['kwh']} kWh by {overview['peak_reading']['household_id']} at {overview['peak_reading']['timestamp']}")
    print(f"Artifacts exported to: {out_dir}\n")

    return overview


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Electricity Consumption Analytics Module")
    parser.add_argument("--sample-mode", action="store_true", help="Run analytics on sample Parquet")
    args = parser.parse_args()

    spark = get_spark_session(app_name="SECA_Analytics")
    run_analytics(sample_mode=args.sample_mode)
    spark.stop()

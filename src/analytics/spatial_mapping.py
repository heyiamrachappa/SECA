"""
Spatial Mapping Utilities for Greater London SmartMeter Telemetry.
Maps anonymized LCLid households to Greater London borough centroids and ACORN
socioeconomic groups (via London Datastore informations_households.csv when present,
or deterministic London district proxies when spatial metadata is unavailable).
"""

import zlib
from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd

from src.utils.config import get_project_root, load_config

# 18 Greater London boroughs with WGS84 centroids and representative ACORN profiles
LONDON_BOROUGHS: List[Dict[str, Any]] = [
    {"zone_id": "LON_01", "borough": "Westminster", "subregion": "Central", "lat": 51.4975, "lon": -0.1357, "default_acorn": "Affluent"},
    {"zone_id": "LON_02", "borough": "Kensington & Chelsea", "subregion": "West", "lat": 51.5020, "lon": -0.1947, "default_acorn": "Affluent"},
    {"zone_id": "LON_03", "borough": "Camden", "subregion": "North Central", "lat": 51.5290, "lon": -0.1255, "default_acorn": "Affluent"},
    {"zone_id": "LON_04", "borough": "Islington", "subregion": "North Central", "lat": 51.5416, "lon": -0.1022, "default_acorn": "Comfortable"},
    {"zone_id": "LON_05", "borough": "Hackney", "subregion": "East", "lat": 51.5450, "lon": -0.0553, "default_acorn": "Adversity"},
    {"zone_id": "LON_06", "borough": "Tower Hamlets", "subregion": "East", "lat": 51.5099, "lon": -0.0059, "default_acorn": "Adversity"},
    {"zone_id": "LON_07", "borough": "Greenwich", "subregion": "South East", "lat": 51.4892, "lon": 0.0648, "default_acorn": "Comfortable"},
    {"zone_id": "LON_08", "borough": "Lewisham", "subregion": "South East", "lat": 51.4415, "lon": -0.0117, "default_acorn": "Adversity"},
    {"zone_id": "LON_09", "borough": "Southwark", "subregion": "South", "lat": 51.5035, "lon": -0.0804, "default_acorn": "Comfortable"},
    {"zone_id": "LON_10", "borough": "Lambeth", "subregion": "South", "lat": 51.4571, "lon": -0.1231, "default_acorn": "Comfortable"},
    {"zone_id": "LON_11", "borough": "Wandsworth", "subregion": "South West", "lat": 51.4571, "lon": -0.1818, "default_acorn": "Affluent"},
    {"zone_id": "LON_12", "borough": "Hammersmith & Fulham", "subregion": "West", "lat": 51.4927, "lon": -0.2339, "default_acorn": "Affluent"},
    {"zone_id": "LON_13", "borough": "Brent", "subregion": "North West", "lat": 51.5588, "lon": -0.2817, "default_acorn": "Comfortable"},
    {"zone_id": "LON_14", "borough": "Barnet", "subregion": "North", "lat": 51.6252, "lon": -0.1517, "default_acorn": "Affluent"},
    {"zone_id": "LON_15", "borough": "Haringey", "subregion": "North", "lat": 51.5906, "lon": -0.1110, "default_acorn": "Comfortable"},
    {"zone_id": "LON_16", "borough": "Newham", "subregion": "East", "lat": 51.5077, "lon": 0.0469, "default_acorn": "Adversity"},
    {"zone_id": "LON_17", "borough": "Ealing", "subregion": "West", "lat": 51.5130, "lon": -0.3089, "default_acorn": "Comfortable"},
    {"zone_id": "LON_18", "borough": "Croydon", "subregion": "South", "lat": 51.3762, "lon": -0.0982, "default_acorn": "Comfortable"},
]

# Maps Low Carbon London ACORN codes (ACORN-A..Q, U) to Greater London borough indices
ACORN_TO_ZONE_INDEX: Dict[str, int] = {
    "ACORN-A": 0,   # Westminster
    "ACORN-B": 1,   # Kensington & Chelsea
    "ACORN-C": 2,   # Camden
    "ACORN-D": 10,  # Wandsworth
    "ACORN-E": 11,  # Hammersmith & Fulham
    "ACORN-F": 13,  # Barnet
    "ACORN-G": 3,   # Islington
    "ACORN-H": 16,  # Ealing
    "ACORN-I": 6,   # Greenwich
    "ACORN-J": 8,   # Southwark
    "ACORN-K": 9,   # Lambeth
    "ACORN-L": 12,  # Brent
    "ACORN-M": 14,  # Haringey
    "ACORN-N": 17,  # Croydon
    "ACORN-O": 4,   # Hackney
    "ACORN-P": 5,   # Tower Hamlets
    "ACORN-Q": 7,   # Lewisham
    "ACORN-U": 15,  # Newham
}


def find_household_metadata_csv() -> Optional[Path]:
    """Locates London Datastore informations_households.csv if available locally."""
    root = get_project_root()
    config = load_config()
    candidates = [
        root / config["paths"]["raw_data_dir"] / "informations_households.csv",
        root / "dataset" / "informations_households.csv",
        root / config["paths"]["sample_data_dir"] / "informations_households.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def deterministic_zone_index(household_id: str) -> int:
    """Computes a stable, cross-platform London borough index from an anonymized meter ID."""
    crc = zlib.crc32(str(household_id).encode("utf-8")) & 0xFFFFFFFF
    return crc % len(LONDON_BOROUGHS)


def assign_london_zones_pandas(
    household_ids: List[str],
    metadata_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Assigns each household_id to a Greater London borough centroid and ACORN group.
    Uses informations_households.csv when provided; otherwise uses deterministic district proxy.
    """
    acorn_lookup: Dict[str, Dict[str, str]] = {}
    if metadata_df is not None and not metadata_df.empty and "LCLid" in metadata_df.columns:
        for _, row in metadata_df.iterrows():
            lcl = str(row["LCLid"]).strip()
            acorn_lookup[lcl] = {
                "acorn": str(row.get("Acorn", "ACORN-U")).strip(),
                "acorn_group": str(row.get("Acorn_grouped", "Unknown")).strip(),
            }

    records = []
    for hh_id in sorted(set(str(h) for h in household_ids)):
        if hh_id in acorn_lookup:
            acorn_code = acorn_lookup[hh_id]["acorn"]
            acorn_group = acorn_lookup[hh_id]["acorn_group"]
            idx = ACORN_TO_ZONE_INDEX.get(acorn_code, deterministic_zone_index(hh_id))
            spatial_source = "acorn_metadata"
        else:
            idx = deterministic_zone_index(hh_id)
            acorn_group = LONDON_BOROUGHS[idx]["default_acorn"]
            spatial_source = "deterministic_district_proxy"

        zone = LONDON_BOROUGHS[idx]
        records.append({
            "household_id": hh_id,
            "zone_id": zone["zone_id"],
            "borough": zone["borough"],
            "subregion": zone["subregion"],
            "acorn_group": acorn_group,
            "lat": zone["lat"],
            "lon": zone["lon"],
            "spatial_source": spatial_source,
        })

    return pd.DataFrame(records)


def build_zone_hourly_fallback_pandas(
    hh_hourly_df: Optional[pd.DataFrame],
    hh_summary_df: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """
    Builds a London zone-hourly DataFrame in Pandas from pre-exported household tables
    when london_zone_hourly.csv is not yet present on disk.
    """
    if hh_hourly_df is None or hh_hourly_df.empty:
        return None

    meta_path = find_household_metadata_csv()
    meta_df = pd.read_csv(meta_path) if meta_path else None
    hh_ids = hh_hourly_df["household_id"].unique().tolist()
    zone_map = assign_london_zones_pandas(hh_ids, metadata_df=meta_df)

    merged = pd.merge(hh_hourly_df, zone_map, on="household_id", how="left")
    zone_hourly = (
        merged.groupby(
            ["zone_id", "borough", "subregion", "acorn_group", "lat", "lon", "spatial_source", "hour"],
            as_index=False,
        )
        .agg(
            avg_kwh=("avg_kwh", "mean"),
            total_kwh=("total_kwh", "sum"),
            household_count=("household_id", "nunique"),
        )
        .sort_values(["hour", "zone_id"])
    )
    zone_hourly["max_kwh"] = zone_hourly["avg_kwh"]
    return zone_hourly

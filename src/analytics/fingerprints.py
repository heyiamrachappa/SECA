"""
Visual Energy Fingerprint Helpers for Smart Electricity Analytics.
Computes 2D/3D PCA projections and behavioral load-shape clusters across households
from their 24-hour diurnal consumption profiles.
"""

from typing import List
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def build_household_constellation_df(
    hh_summary_df: pd.DataFrame,
    hh_hourly_df: pd.DataFrame,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Projects every household's 24-hour diurnal load vector into 3D PCA space
    and assigns behavioral load clusters plus extreme-consumer flags.
    """
    if hh_summary_df is None or hh_summary_df.empty or hh_hourly_df is None or hh_hourly_df.empty:
        return pd.DataFrame(
            columns=[
                "household_id", "tariff_type", "total_kwh", "avg_kwh", "max_kwh",
                "pca_1", "pca_2", "pca_3", "pca_distance", "cluster_label", "is_extreme_consumer",
            ]
        )

    hours: List[int] = list(range(24))
    pivot = (
        hh_hourly_df.pivot_table(
            index="household_id",
            columns="hour",
            values="avg_kwh",
            aggfunc="mean",
        )
        .reindex(columns=hours)
        .ffill(axis=1)
        .bfill(axis=1)
        .fillna(0.0)
    )

    merged = pd.merge(
        hh_summary_df.drop_duplicates(subset=["household_id"]),
        pivot.reset_index(),
        on="household_id",
        how="inner",
    )

    if merged.empty:
        return pd.DataFrame()

    feature_matrix = merged[hours].values.astype(float)
    n_samples, n_features = feature_matrix.shape

    if n_samples >= 3:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(feature_matrix)
        n_comp = min(3, n_samples, n_features)
        pca = PCA(n_components=n_comp, random_state=random_state)
        coords = pca.fit_transform(scaled)
        pca_1 = coords[:, 0]
        pca_2 = coords[:, 1] if n_comp >= 2 else np.zeros(n_samples)
        pca_3 = coords[:, 2] if n_comp >= 3 else np.zeros(n_samples)
    elif n_samples == 2:
        pca_1 = np.array([-1.0, 1.0])
        pca_2 = np.array([0.0, 0.0])
        pca_3 = np.array([0.0, 0.0])
    else:
        pca_1 = np.array([0.0])
        pca_2 = np.array([0.0])
        pca_3 = np.array([0.0])

    # Behavioral K-Means clustering ordered by cluster mean consumption
    if n_samples >= 4:
        k = 4
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        raw_clusters = km.fit_predict(StandardScaler().fit_transform(feature_matrix))
        tier_names = ["Low Baseload", "Moderate Diurnal", "Active Evening", "High-Demand Outlier"]
        order_df = (
            pd.DataFrame({"cluster": raw_clusters, "avg_kwh": merged["avg_kwh"].values})
            .groupby("cluster")["avg_kwh"]
            .mean()
            .sort_values()
        )
        cluster_map = {cid: tier_names[rank] for rank, cid in enumerate(order_df.index)}
        cluster_labels = [cluster_map[c] for c in raw_clusters]
    elif n_samples >= 2:
        km = KMeans(n_clusters=2, random_state=random_state, n_init=10)
        raw_clusters = km.fit_predict(feature_matrix)
        order_df = (
            pd.DataFrame({"cluster": raw_clusters, "avg_kwh": merged["avg_kwh"].values})
            .groupby("cluster")["avg_kwh"]
            .mean()
            .sort_values()
        )
        tier_names = ["Standard Baseload", "High-Demand"]
        cluster_map = {cid: tier_names[rank] for rank, cid in enumerate(order_df.index)}
        cluster_labels = [cluster_map[c] for c in raw_clusters]
    else:
        cluster_labels = ["Single Meter"]

    pca_dist = np.sqrt(pca_1 ** 2 + pca_2 ** 2 + pca_3 ** 2)
    dist_threshold = float(np.percentile(pca_dist, 92)) if n_samples >= 10 else float(np.max(pca_dist) + 1.0)

    out = pd.DataFrame({
        "household_id": merged["household_id"].astype(str).values,
        "tariff_type": merged["tariff_type"].astype(str).values if "tariff_type" in merged.columns else "Std",
        "total_kwh": np.round(merged["total_kwh"].astype(float).values, 2),
        "avg_kwh": np.round(merged["avg_kwh"].astype(float).values, 4),
        "max_kwh": np.round(merged["max_kwh"].astype(float).values, 4) if "max_kwh" in merged.columns else np.round(merged["avg_kwh"].astype(float).values, 4),
        "pca_1": np.round(pca_1, 4),
        "pca_2": np.round(pca_2, 4),
        "pca_3": np.round(pca_3, 4),
        "pca_distance": np.round(pca_dist, 4),
        "cluster_label": cluster_labels,
        "is_extreme_consumer": pca_dist >= dist_threshold,
    })
    return out.sort_values("total_kwh", ascending=False).reset_index(drop=True)

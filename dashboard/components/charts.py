"""
Plotly Chart Builders for the Smart Electricity Analytics Dashboard.
Styled in Midnight Obsidian & Electric Indigo-Violet with smooth spline curves,
translucent violet area gradients, and clean minimal grids.
"""

from typing import Dict, Optional, Tuple
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import pandas as pd
import numpy as np

from src.analytics.spatial_mapping import assign_london_zones_pandas

CHART_THEME = "plotly_dark"
FONT_FAMILY = "Plus Jakarta Sans, Inter, -apple-system, BlinkMacSystemFont, sans-serif"

# Midnight Obsidian & Electric Indigo-Violet Palette
COLOR_PRIMARY = "#8b5cf6"        # Electric Violet
COLOR_PRIMARY_LIGHT = "#a78bfa"  # Soft Lavender Glow
COLOR_INDIGO = "#6366f1"         # Royal Indigo
COLOR_SECONDARY = "#38bdf8"      # Cool Periwinkle / Sky
COLOR_ALERT = "#fb7185"          # Luminous Rose (High Anomaly)
COLOR_WARNING = "#fbbf24"        # Warm Amber (Low Anomaly / Baseline)
COLOR_SUCCESS = "#34d399"        # Emerald Mint (Forecast)
BG_COLOR = "rgba(11, 12, 24, 0)"
GRID_COLOR = "rgba(139, 92, 246, 0.11)"
TEXT_MUTED = "#94a3b8"


def _apply_saas_layout(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", **extra) -> go.Figure:
    """Applies unified Midnight Obsidian & Electric Violet styling to any Plotly figure."""
    layout_args = dict(
        template=CHART_THEME,
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(family=FONT_FAMILY, size=16, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        font=dict(family=FONT_FAMILY, size=12, color="#cbd5e1"),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=45, r=25, t=58, b=45),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#121329",
            bordercolor="rgba(139, 92, 246, 0.55)",
            font=dict(family=FONT_FAMILY, size=12, color="#f8fafc")
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#cbd5e1")
        ),
    )
    layout_args.update(extra)
    fig.update_layout(**layout_args)
    fig.update_xaxes(
        title_text=x_title,
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=TEXT_MUTED, size=11),
        title_font=dict(color="#cbd5e1", size=12),
    )
    fig.update_yaxes(
        title_text=y_title,
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=TEXT_MUTED, size=11),
        title_font=dict(color="#cbd5e1", size=12),
    )
    return fig


def create_hourly_profile_chart(df: pd.DataFrame) -> go.Figure:
    """Renders 24-hour diurnal profile with glowing violet spline and area gradient."""
    fig = go.Figure()

    if "std_kwh" in df.columns:
        upper = df["avg_kwh"] + df["std_kwh"]
        lower = np.maximum(0, df["avg_kwh"] - df["std_kwh"])

        fig.add_trace(go.Scatter(
            x=df["hour"], y=upper,
            mode="lines",
            line=dict(width=0, shape="spline"),
            showlegend=False, hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=df["hour"], y=lower,
            mode="lines",
            line=dict(width=0, shape="spline"),
            fill="tonexty",
            fillcolor="rgba(99, 102, 241, 0.14)",
            name="± 1 Std Dev", hoverinfo="skip"
        ))

    fig.add_trace(go.Scatter(
        x=df["hour"], y=df["avg_kwh"],
        mode="lines+markers",
        fill="tozeroy",
        fillcolor="rgba(139, 92, 246, 0.18)",
        line=dict(color=COLOR_PRIMARY_LIGHT, width=3, shape="spline"),
        marker=dict(size=7, color="#ffffff", line=dict(color=COLOR_PRIMARY, width=2)),
        name="Avg Consumption (kWh)",
        hovertemplate="Hour %{x}:00<br>Average: <b>%{y:.4f} kWh</b><extra></extra>"
    ))

    _apply_saas_layout(
        fig,
        title="24-Hour Diurnal Electricity Consumption Profile",
        x_title="Hour of Day (0 - 23)",
        y_title="Consumption (kWh / half-hour)"
    )
    fig.update_xaxes(dtick=1)
    return fig


def create_daily_trend_chart(df: pd.DataFrame) -> go.Figure:
    """Renders daily aggregated consumption over time with violet glow and range slider."""
    fig = go.Figure()

    dates = pd.to_datetime(df["date"])
    fig.add_trace(go.Scatter(
        x=dates,
        y=df["total_kwh"],
        mode="lines",
        fill="tozeroy",
        fillcolor="rgba(99, 102, 241, 0.15)",
        line=dict(color=COLOR_PRIMARY, width=2, shape="spline"),
        name="Daily Total (kWh)",
        hovertemplate="Date: %{x|%Y-%m-%d}<br>Total: <b>%{y:,.1f} kWh</b><extra></extra>"
    ))

    ma_7 = df["total_kwh"].rolling(7, min_periods=1).mean()
    fig.add_trace(go.Scatter(
        x=dates,
        y=ma_7,
        mode="lines",
        line=dict(color=COLOR_SECONDARY, width=2.4, dash="dot", shape="spline"),
        name="7-Day Moving Avg",
        hovertemplate="Date: %{x|%Y-%m-%d}<br>7-Day MA: <b>%{y:,.1f} kWh</b><extra></extra>"
    ))

    _apply_saas_layout(
        fig,
        title="Historical Daily Electricity Demand Trend",
        x_title="Timeline",
        y_title="Total Grid Load (kWh)"
    )
    fig.update_xaxes(
        rangeslider=dict(visible=True, bgcolor="rgba(18, 19, 41, 0.7)", bordercolor="rgba(139, 92, 246, 0.25)")
    )
    return fig


def create_weekday_weekend_chart(df: pd.DataFrame) -> go.Figure:
    """Compares Weekday vs Weekend hourly load curves."""
    fig = px.line(
        df,
        x="hour",
        y="avg_kwh",
        color="day_type",
        color_discrete_map={"Weekday": COLOR_PRIMARY_LIGHT, "Weekend": COLOR_SECONDARY},
        markers=True,
        template=CHART_THEME,
    )
    fig.update_traces(line=dict(width=3, shape="spline"), marker=dict(size=6))
    _apply_saas_layout(
        fig,
        title="Weekday vs Weekend Load Curve Comparison",
        x_title="Hour of Day (0 - 23)",
        y_title="Average Consumption (kWh / half-hour)"
    )
    fig.update_xaxes(dtick=1)
    return fig


def create_monthly_chart(df: pd.DataFrame) -> go.Figure:
    """Renders monthly consumption bar chart with indigo-violet gradient scale."""
    df_copy = df.copy()
    df_copy["period"] = df_copy["year"].astype(str) + "-" + df_copy["month"].astype(str).str.zfill(2)

    fig = px.bar(
        df_copy,
        x="period",
        y="total_kwh",
        color="total_kwh",
        color_continuous_scale=["#1e1b6b", "#4f46e5", "#8b5cf6", "#c4b5fd"],
        template=CHART_THEME,
    )
    fig.update_traces(marker_line_width=0)
    _apply_saas_layout(
        fig,
        title="Monthly Total Electricity Consumption",
        x_title="Month (YYYY-MM)",
        y_title="Total Electricity (kWh)",
        coloraxis_showscale=False
    )
    return fig


def create_actual_vs_predicted_chart(df: pd.DataFrame, model_col: str, model_name: str) -> go.Figure:
    """Renders actual vs predicted time-series with clean glowing contrast."""
    fig = go.Figure()
    timestamps = pd.to_datetime(df["timestamp"])

    fig.add_trace(go.Scatter(
        x=timestamps,
        y=df["actual_kwh"],
        mode="lines",
        line=dict(color="#64748b", width=1.8),
        name="Actual Load (kWh)",
        hovertemplate="%{x}<br>Actual: <b>%{y:.2f} kWh</b><extra></extra>"
    ))

    pred_color = COLOR_PRIMARY_LIGHT if "random" in model_col else COLOR_SECONDARY
    fill_rgba = "rgba(139, 92, 246, 0.14)" if "random" in model_col else "rgba(56, 189, 248, 0.12)"

    fig.add_trace(go.Scatter(
        x=timestamps,
        y=df[model_col],
        mode="lines",
        fill="tozeroy",
        fillcolor=fill_rgba,
        line=dict(color=pred_color, width=2.2),
        name=f"Predicted ({model_name})",
        hovertemplate="%{x}<br>Pred: <b>%{y:.2f} kWh</b><extra></extra>"
    ))

    _apply_saas_layout(
        fig,
        title=f"Actual vs Predicted Demand: {model_name}",
        x_title="Test Set Chronological Timeline",
        y_title="Hourly Grid Load (kWh)"
    )
    return fig


def create_future_forecast_chart(df: pd.DataFrame) -> go.Figure:
    """Renders future 24-hour demand forecast with confidence intervals."""
    fig = go.Figure()
    timestamps = pd.to_datetime(df["timestamp"])

    fig.add_trace(go.Scatter(
        x=timestamps, y=df["upper_bound_80"],
        mode="lines", line=dict(width=0, shape="spline"),
        showlegend=False, hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=timestamps, y=df["lower_bound_80"],
        mode="lines", line=dict(width=0, shape="spline"),
        fill="tonexty", fillcolor="rgba(139, 92, 246, 0.18)",
        name="80% Prediction Interval", hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(
        x=timestamps, y=df["forecast_random_forest"],
        mode="lines+markers",
        line=dict(color=COLOR_PRIMARY_LIGHT, width=3, shape="spline"),
        marker=dict(size=6, color="#ffffff", line=dict(color=COLOR_PRIMARY, width=2)),
        name="Random Forest Forecast",
        hovertemplate="%{x}<br>Forecast: <b>%{y:.2f} kWh</b><extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=timestamps, y=df["forecast_linear_regression"],
        mode="lines",
        line=dict(color=COLOR_SECONDARY, width=2, dash="dot", shape="spline"),
        name="Linear Regression Baseline",
        hovertemplate="%{x}<br>LR Baseline: <b>%{y:.2f} kWh</b><extra></extra>"
    ))

    _apply_saas_layout(
        fig,
        title="24-Hour Ahead Out-of-Sample Demand Forecast",
        x_title="Future Forecast Horizon (Next 24 Hours)",
        y_title="Projected Hourly Load (kWh)"
    )
    return fig


def create_feature_importance_chart(df: pd.DataFrame) -> go.Figure:
    """Renders horizontal bar chart of top ML feature importances."""
    top_10 = df.head(10).sort_values("importance", ascending=True)
    fig = px.bar(
        top_10,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale=["#312e81", "#6366f1", "#a78bfa"],
        template=CHART_THEME,
    )
    fig.update_traces(marker_line_width=0)
    _apply_saas_layout(
        fig,
        title="Top 10 Feature Importances (Random Forest)",
        x_title="Relative Importance Score",
        y_title="Engineered Feature",
        coloraxis_showscale=False,
        hovermode="y unified"
    )
    return fig


def create_anomaly_scatter_chart(df: pd.DataFrame) -> go.Figure:
    """Visualizes detected anomalies against normal readings."""
    plot_df = df.copy()
    scores = pd.to_numeric(plot_df.get("anomaly_score", 0.05), errors="coerce").fillna(0.05)
    z_fallback = pd.to_numeric(plot_df.get("z_score", 0.0), errors="coerce").abs().fillna(0.0) * 0.05
    # Z-score-only anomalies can have negative -decision_function scores; clamp marker sizes >= 0.02
    plot_df["marker_size"] = np.maximum(np.where(scores > 0, scores, z_fallback), 0.02)

    fig = px.scatter(
        plot_df,
        x=pd.to_datetime(plot_df["timestamp"]),
        y="consumption_kwh",
        color="anomaly_category",
        color_discrete_map={
            "NORMAL": "#475569",
            "HIGH_CONSUMPTION": COLOR_ALERT,
            "LOW_CONSUMPTION": COLOR_WARNING
        },
        size="marker_size",
        size_max=12,
        hover_data=[c for c in ["household_id", "anomaly_score", "z_score"] if c in plot_df.columns],
        opacity=0.88,
        template=CHART_THEME,
    )
    _apply_saas_layout(
        fig,
        title="Detected Consumption Anomalies vs Historical Baseline",
        x_title="Timestamp",
        y_title="Reading Consumption (kWh)",
        hovermode="closest"
    )
    return fig


def create_anomaly_hourly_dist_chart(df: pd.DataFrame) -> go.Figure:
    """Renders hourly distribution of anomalies."""
    y_cols = [c for c in ["HIGH_CONSUMPTION", "LOW_CONSUMPTION"] if c in df.columns]
    if not y_cols:
        y_cols = list(df.columns[1:])
    fig = px.bar(
        df,
        x="hour",
        y=y_cols,
        template=CHART_THEME,
        color_discrete_map={"HIGH_CONSUMPTION": COLOR_ALERT, "LOW_CONSUMPTION": COLOR_WARNING}
    )
    fig.update_traces(marker_line_width=0)
    _apply_saas_layout(
        fig,
        title="Diurnal Anomaly Distribution (By Hour of Day)",
        x_title="Hour of Day (0 - 23)",
        y_title="Anomaly Event Count",
        barmode="stack"
    )
    fig.update_xaxes(dtick=1)
    return fig


def create_household_profile_chart(df: pd.DataFrame, household_id: str) -> go.Figure:
    """Renders an individual household's 24-hour diurnal load curve in the Electric Violet theme."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["hour"],
        y=df["avg_kwh"],
        mode="lines+markers",
        fill="tozeroy",
        fillcolor="rgba(139, 92, 246, 0.22)",
        line=dict(color=COLOR_PRIMARY_LIGHT, width=3, shape="spline"),
        marker=dict(size=7, color="#ffffff", line=dict(color=COLOR_PRIMARY, width=2)),
        name=f"Household {household_id}",
        hovertemplate="Hour %{x}:00<br>Avg: <b>%{y:.4f} kWh</b><extra></extra>"
    ))
    _apply_saas_layout(
        fig,
        title=f"24-Hour Diurnal Load Profile: Household {household_id}",
        x_title="Hour of Day (0 - 23)",
        y_title="Average Consumption (kWh / half-hour)"
    )
    fig.update_xaxes(dtick=1)
    return fig


def _prepare_terrain_buckets(
    df_matrix: pd.DataFrame,
    df_anomalies: Optional[pd.DataFrame] = None,
    granularity: str = "Auto",
    metric_col: str = "avg_kwh"
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Aggregates daily-hourly matrix and anomaly events into chronological periods
    ('Daily', 'Weekly', or 'Monthly') for 3D terrain and time-lapse animations.
    """
    df = df_matrix.copy()
    df["dt"] = pd.to_datetime(df["date"])

    n_months = df["dt"].dt.to_period("M").nunique()
    n_weeks = df["dt"].dt.to_period("W").nunique()

    if granularity == "Auto":
        if n_months >= 6:
            resolved_gran = "Monthly"
        elif n_weeks >= 4:
            resolved_gran = "Weekly"
        else:
            resolved_gran = "Daily"
    else:
        resolved_gran = granularity

    def _assign_period(ts_series: pd.Series) -> pd.Series:
        if resolved_gran == "Monthly":
            return ts_series.dt.to_period("M").astype(str)
        if resolved_gran == "Weekly":
            iso = ts_series.dt.isocalendar()
            return iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
        return ts_series.dt.strftime("%Y-%m-%d")

    df["period"] = _assign_period(df["dt"])
    agg_func = "sum" if metric_col == "total_kwh" else "mean"

    grouped = (
        df.groupby(["period", "hour"], as_index=False)
        .agg(
            load_val=(metric_col, agg_func),
            peak_val=("max_kwh", "max"),
        )
        .sort_values(["period", "hour"])
    )

    anom_grouped = pd.DataFrame(columns=["period", "hour", "anomaly_count", "max_score"])
    if df_anomalies is not None and not df_anomalies.empty and "timestamp" in df_anomalies.columns:
        anom = df_anomalies.copy()
        anom["ts"] = pd.to_datetime(anom["timestamp"], errors="coerce")
        anom = anom.dropna(subset=["ts"])
        if not anom.empty:
            anom["period"] = _assign_period(anom["ts"])
            anom["hour"] = anom["ts"].dt.hour
            anom_grouped = (
                anom.groupby(["period", "hour"], as_index=False)
                .agg(
                    anomaly_count=("consumption_kwh", "count"),
                    max_score=("anomaly_score", "max") if "anomaly_score" in anom.columns else ("consumption_kwh", "max"),
                )
            )

    return grouped, anom_grouped, resolved_gran


def create_3d_energy_terrain_chart(
    df_matrix: pd.DataFrame,
    df_anomalies: Optional[pd.DataFrame] = None,
    granularity: str = "Auto",
    metric_col: str = "avg_kwh",
    show_anomalies: bool = True
) -> Tuple[go.Figure, str]:
    """
    Renders a rotatable 3D load surface (Hour x Period x Grid Load kWh) with glowing
    topographic contours and optional 3D anomaly spark overlays.
    """
    grouped, anom_grouped, resolved_gran = _prepare_terrain_buckets(
        df_matrix, df_anomalies=df_anomalies, granularity=granularity, metric_col=metric_col
    )

    periods = sorted(grouped["period"].unique().tolist())
    hours = list(range(24))

    pivot = (
        grouped.pivot(index="period", columns="hour", values="load_val")
        .reindex(index=periods, columns=hours)
        .ffill(axis=1)
        .bfill(axis=1)
        .fillna(0.0)
    )

    # go.Surface requires at least 2 rows on Y to form a mesh
    if len(periods) == 1:
        periods = [f"{periods[0]} (Start)", f"{periods[0]} (End)"]
        z_values = np.vstack([pivot.values, pivot.values])
    else:
        z_values = pivot.values

    y_indices = list(range(len(periods)))
    unit_label = "Total Grid Load (kWh)" if metric_col == "total_kwh" else "Avg Interval Load (kWh)"

    hover_text = [
        [
            f"Period: <b>{periods[r]}</b><br>Hour: <b>{hours[c]:02d}:00</b><br>{unit_label}: <b>{z_values[r, c]:,.3f} kWh</b>"
            for c in range(len(hours))
        ]
        for r in range(len(periods))
    ]

    terrain_colorscale = [
        [0.0, "#070812"],
        [0.20, "#1e1b4b"],
        [0.45, "#4338ca"],
        [0.68, "#7c3aed"],
        [0.85, "#c084fc"],
        [1.0, "#fb7185"],
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=hours,
            y=y_indices,
            z=z_values,
            text=hover_text,
            hoverinfo="text",
            colorscale=terrain_colorscale,
            colorbar=dict(
                title=dict(text="kWh", font=dict(color="#cbd5e1", size=12)),
                tickfont=dict(color="#94a3b8", size=11),
                thickness=14,
                len=0.72,
                bgcolor="rgba(11, 12, 24, 0.6)",
                bordercolor="rgba(139, 92, 246, 0.25)",
                borderwidth=1,
            ),
            contours=dict(
                z=dict(
                    show=True,
                    usecolormap=True,
                    highlightcolor="#f8fafc",
                    project=dict(z=False),
                )
            ),
            lighting=dict(ambient=0.65, diffuse=0.75, specular=0.45, roughness=0.45),
            name="Load Terrain",
        )
    )

    if show_anomalies and not anom_grouped.empty:
        period_to_idx = {p: idx for idx, p in enumerate(periods)}
        valid_anom = anom_grouped[anom_grouped["period"].isin(period_to_idx)].copy()
        if not valid_anom.empty:
            z_offset = max(float(np.max(z_values)) * 0.035, 0.01)
            ax, ay, az, atext = [], [], [], []
            for _, row in valid_anom.iterrows():
                p_idx = period_to_idx[row["period"]]
                h_idx = int(row["hour"])
                if 0 <= h_idx < 24:
                    ax.append(h_idx)
                    ay.append(p_idx)
                    az.append(float(z_values[p_idx, h_idx]) + z_offset)
                    atext.append(
                        f"<b>Anomaly Spark</b><br>Period: {row['period']}<br>Hour: {h_idx:02d}:00"
                        f"<br>Flagged Events: <b>{int(row['anomaly_count'])}</b>"
                    )
            if ax:
                fig.add_trace(
                    go.Scatter3d(
                        x=ax,
                        y=ay,
                        z=az,
                        mode="markers",
                        text=atext,
                        hoverinfo="text",
                        marker=dict(
                            size=5,
                            color="#ff2e63",
                            symbol="diamond",
                            line=dict(color="#ffffff", width=1),
                            opacity=0.95,
                        ),
                        name="Anomaly Sparks",
                    )
                )

    tick_step = max(1, len(periods) // 8)
    tick_vals = y_indices[::tick_step]
    tick_text = [periods[i] for i in tick_vals]

    fig.update_layout(
        template=CHART_THEME,
        title=dict(
            text=f"<b>3D Energy Terrain ({resolved_gran} Ridges & Valleys)</b>",
            font=dict(family=FONT_FAMILY, size=16, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        font=dict(family=FONT_FAMILY, size=12, color="#cbd5e1"),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        margin=dict(l=10, r=10, t=55, b=10),
        height=600,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#cbd5e1"),
        ),
        scene=dict(
            bgcolor="rgba(6, 6, 13, 0)",
            xaxis=dict(
                title="Hour of Day (0-23)",
                dtick=3,
                gridcolor="rgba(139, 92, 246, 0.22)",
                backgroundcolor="rgba(11, 12, 24, 0.55)",
                showbackground=True,
                color="#cbd5e1",
            ),
            yaxis=dict(
                title=f"Timeline ({resolved_gran})",
                tickmode="array",
                tickvals=tick_vals,
                ticktext=tick_text,
                gridcolor="rgba(139, 92, 246, 0.22)",
                backgroundcolor="rgba(11, 12, 24, 0.55)",
                showbackground=True,
                color="#cbd5e1",
            ),
            zaxis=dict(
                title=unit_label,
                gridcolor="rgba(139, 92, 246, 0.22)",
                backgroundcolor="rgba(11, 12, 24, 0.55)",
                showbackground=True,
                color="#cbd5e1",
            ),
            camera=dict(eye=dict(x=1.55, y=-1.65, z=1.12)),
        ),
    )
    return fig, resolved_gran


def create_grid_pulse_timelapse_chart(
    df_matrix: pd.DataFrame,
    df_anomalies: Optional[pd.DataFrame] = None,
    granularity: str = "Auto",
    metric_col: str = "avg_kwh",
    show_anomalies: bool = True
) -> Tuple[go.Figure, str]:
    """
    Renders a playable chronological time-lapse animation of the 24-hour load wave,
    peak surges, and red anomaly sparks with Play/Pause and timeline scrubber controls.
    """
    grouped, anom_grouped, resolved_gran = _prepare_terrain_buckets(
        df_matrix, df_anomalies=df_anomalies, granularity=granularity, metric_col=metric_col
    )

    periods = sorted(grouped["period"].unique().tolist())
    # Cap daily animations at 90 evenly spaced frames for responsive browser playback
    if len(periods) > 90:
        indices = np.linspace(0, len(periods) - 1, 90, dtype=int)
        periods = [periods[i] for i in indices]

    hours = list(range(24))
    global_baseline = (
        grouped.groupby("hour")["load_val"].mean().reindex(hours).ffill().bfill().fillna(0.0)
    )
    y_max = max(float(grouped["load_val"].max()), float(global_baseline.max()), 0.1) * 1.18
    unit_label = "Total Grid Load (kWh)" if metric_col == "total_kwh" else "Avg Load (kWh / interval)"

    def _frame_traces(period_key: str):
        sub = (
            grouped[grouped["period"] == period_key]
            .set_index("hour")["load_val"]
            .reindex(hours)
            .ffill()
            .bfill()
            .fillna(0.0)
        )
        peak_hour = int(sub.idxmax())
        peak_val = float(sub.max())

        anom_x, anom_y, anom_text = [], [], []
        if show_anomalies and not anom_grouped.empty:
            p_anom = anom_grouped[anom_grouped["period"] == period_key]
            for _, r in p_anom.iterrows():
                h = int(r["hour"])
                if 0 <= h < 24:
                    anom_x.append(h)
                    anom_y.append(float(sub.loc[h]))
                    anom_text.append(
                        f"Anomaly Spark ({period_key} {h:02d}:00): {int(r['anomaly_count'])} flagged"
                    )

        return [
            go.Scatter(
                x=hours,
                y=global_baseline.values,
                mode="lines",
                line=dict(color="#64748b", width=1.6, dash="dot", shape="spline"),
                name="Overall Baseline",
                hovertemplate="Hour %{x}:00<br>Baseline: <b>%{y:,.3f} kWh</b><extra></extra>",
            ),
            go.Scatter(
                x=hours,
                y=sub.values,
                mode="lines+markers",
                fill="tozeroy",
                fillcolor="rgba(139, 92, 246, 0.22)",
                line=dict(color=COLOR_PRIMARY_LIGHT, width=3, shape="spline"),
                marker=dict(size=6, color="#ffffff", line=dict(color=COLOR_PRIMARY, width=2)),
                name=f"Load Wave ({resolved_gran})",
                hovertemplate="Hour %{x}:00<br>Load: <b>%{y:,.3f} kWh</b><extra></extra>",
            ),
            go.Scatter(
                x=[peak_hour],
                y=[peak_val],
                mode="markers",
                marker=dict(size=13, color=COLOR_SECONDARY, symbol="circle", line=dict(color="#ffffff", width=2)),
                name="Period Peak Surge",
                hovertemplate=f"Peak Surge ({period_key})<br>Hour %{{x}}:00: <b>%{{y:,.3f}} kWh</b><extra></extra>",
            ),
            go.Scatter(
                x=anom_x,
                y=anom_y,
                mode="markers",
                text=anom_text,
                hoverinfo="text" if anom_x else "skip",
                marker=dict(size=12, color="#ff2e63", symbol="diamond", line=dict(color="#ffffff", width=1.5)),
                name="Anomaly Sparks",
            ),
        ]

    first_period = periods[0]
    initial_data = _frame_traces(first_period)
    frames = [
        go.Frame(
            data=_frame_traces(p),
            name=p,
            layout=go.Layout(
                title=dict(text=f"<b>Grid Pulse Time-Lapse Replay · {p} ({resolved_gran})</b>")
            ),
        )
        for p in periods
    ]

    slider_steps = [
        dict(
            method="animate",
            args=[[p], dict(mode="immediate", frame=dict(duration=450, redraw=True), transition=dict(duration=220))],
            label=p,
        )
        for p in periods
    ]

    fig = go.Figure(data=initial_data, frames=frames)
    _apply_saas_layout(
        fig,
        title=f"Grid Pulse Time-Lapse Replay · {first_period} ({resolved_gran})",
        x_title="Hour of Day (0 - 23)",
        y_title=unit_label,
        height=470,
        margin=dict(l=50, r=25, t=72, b=95),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.0,
                y=-0.22,
                xanchor="left",
                yanchor="top",
                direction="left",
                pad=dict(r=10, t=8),
                bgcolor="#121329",
                bordercolor="rgba(139, 92, 246, 0.45)",
                borderwidth=1,
                font=dict(color="#f8fafc", size=12),
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=450, redraw=True),
                                transition=dict(duration=220),
                                fromcurrent=True,
                                mode="immediate",
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                mode="immediate",
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                yanchor="top",
                xanchor="left",
                currentvalue=dict(
                    font=dict(size=12, color="#c4b5fd"),
                    prefix="Period: ",
                    visible=True,
                    xanchor="right",
                ),
                transition=dict(duration=220, easing="cubic-in-out"),
                pad=dict(b=8, t=10),
                len=0.78,
                x=0.22,
                y=-0.18,
                bgcolor="#121329",
                bordercolor="rgba(139, 92, 246, 0.35)",
                activebgcolor="#8b5cf6",
                tickcolor="#64748b",
                font=dict(color="#94a3b8", size=10),
                steps=slider_steps,
            )
        ],
    )
    fig.update_xaxes(dtick=1, range=[-0.5, 23.5])
    fig.update_yaxes(range=[0, y_max])
    return fig, resolved_gran


def prepare_london_hour_snapshot(
    df_zone_hourly: pd.DataFrame,
    selected_hour: int,
    df_anomalies: Optional[pd.DataFrame] = None,
    df_hh_zone_map: Optional[pd.DataFrame] = None,
    metric_col: str = "avg_kwh",
    tower_height_scale: float = 1.0,
    stress_threshold_pct: float = 2.0,
) -> pd.DataFrame:
    """
    Prepares a single-hour Greater London zone snapshot for PyDeck 3D extruded towers,
    normalizing tower height against the global 24-hour peak so towers rise and fall
    naturally as the user scrubs 00:00-23:00, and attaching crimson/amber anomaly pulses.
    """
    global_max = max(float(df_zone_hourly[metric_col].max()), 1e-6)
    hour_df = df_zone_hourly[df_zone_hourly["hour"] == int(selected_hour)].copy()

    if hour_df.empty:
        return hour_df

    # Compute zone-level anomaly counts at selected_hour
    zone_anom_counts: Dict[str, int] = {}
    zone_anom_scores: Dict[str, float] = {}
    if df_anomalies is not None and not df_anomalies.empty and "household_id" in df_anomalies.columns:
        anom = df_anomalies.copy()
        if "hour" not in anom.columns and "timestamp" in anom.columns:
            anom["hour"] = pd.to_datetime(anom["timestamp"], errors="coerce").dt.hour
        anom_hour = anom[anom["hour"] == int(selected_hour)] if "hour" in anom.columns else anom

        if not anom_hour.empty:
            if df_hh_zone_map is not None and not df_hh_zone_map.empty:
                zone_lookup = df_hh_zone_map[["household_id", "zone_id"]].drop_duplicates()
            else:
                zone_lookup = assign_london_zones_pandas(anom_hour["household_id"].unique().tolist())[
                    ["household_id", "zone_id"]
                ]

            merged_anom = pd.merge(anom_hour, zone_lookup, on="household_id", how="inner")
            if not merged_anom.empty:
                agg_anom = merged_anom.groupby("zone_id", as_index=False).agg(
                    cnt=("household_id", "count"),
                    max_score=("anomaly_score", "max") if "anomaly_score" in merged_anom.columns else ("household_id", "count"),
                )
                zone_anom_counts = dict(zip(agg_anom["zone_id"], agg_anom["cnt"]))
                zone_anom_scores = dict(zip(agg_anom["zone_id"], agg_anom["max_score"]))

    hour_df["anomaly_events"] = hour_df["zone_id"].map(zone_anom_counts).fillna(0).astype(int)
    hour_df["max_anomaly_score"] = hour_df["zone_id"].map(zone_anom_scores).fillna(0.0).astype(float)

    denom_col = "reading_count" if "reading_count" in hour_df.columns else "household_count"
    hour_df["anomaly_rate_pct"] = np.where(
        hour_df[denom_col] > 0,
        np.round((hour_df["anomaly_events"] / hour_df[denom_col]) * 100.0, 2),
        0.0,
    )

    # Normalize tower height against 24h global max (400m base .. 11000m peak * scale)
    rel_load = np.clip(hour_df[metric_col].astype(float) / global_max, 0.02, 1.0)
    hour_df["elevation_meters"] = np.round((400.0 + rel_load * 10600.0) * float(tower_height_scale), 1)
    hour_df["load_formatted"] = hour_df[metric_col].apply(
        lambda v: f"{v:,.3f} kWh" if metric_col == "avg_kwh" else f"{v:,.1f} kWh"
    )
    hour_df["hour_label"] = f"{int(selected_hour):02d}:00"

    # Determine stress tier & RGBA tower color
    fill_colors = []
    stress_levels = []
    pulse_radii = []
    pulse_fills = []
    pulse_lines = []

    for _, row in hour_df.iterrows():
        rate = float(row["anomaly_rate_pct"])
        ev = int(row["anomaly_events"])
        load_ratio = float(row[metric_col]) / global_max

        if ev > 0 and rate >= float(stress_threshold_pct):
            stress_levels.append("CRITICAL")
            fill_colors.append([251, 46, 99, 240])      # Luminous Crimson
            pulse_radii.append(1650 + min(ev * 40, 900))
            pulse_fills.append([251, 46, 99, 75])
            pulse_lines.append([251, 113, 133, 240])
        elif ev > 0:
            stress_levels.append("ELEVATED")
            fill_colors.append([251, 191, 36, 232])     # Warm Amber
            pulse_radii.append(1350 + min(ev * 30, 700))
            pulse_fills.append([251, 191, 36, 65])
            pulse_lines.append([251, 191, 36, 225])
        else:
            stress_levels.append("NORMAL")
            # Gradient from Royal Indigo to glowing Electric Violet
            r = int(88 + load_ratio * 95)
            g = int(52 + load_ratio * 82)
            b = int(218 + load_ratio * 37)
            fill_colors.append([min(r, 255), min(g, 255), min(b, 255), 220])
            pulse_radii.append(0)
            pulse_fills.append([0, 0, 0, 0])
            pulse_lines.append([0, 0, 0, 0])

    hour_df["stress_level"] = stress_levels
    hour_df["fill_color"] = fill_colors
    hour_df["pulse_radius"] = pulse_radii
    hour_df["pulse_fill_color"] = pulse_fills
    hour_df["pulse_line_color"] = pulse_lines

    return hour_df.sort_values(metric_col, ascending=False).reset_index(drop=True)


def create_london_grid_pydeck_map(
    df_snapshot: pd.DataFrame,
    selected_hour: int,
) -> pdk.Deck:
    """
    Creates a Midnight Obsidian PyDeck 3D map with extruded ColumnLayer energy towers
    and ScatterplotLayer anomaly stress pulses across Greater London districts.
    """
    layers = []

    stress_df = df_snapshot[df_snapshot["stress_level"] != "NORMAL"]
    if not stress_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=stress_df,
                get_position="[lon, lat]",
                get_radius="pulse_radius",
                get_fill_color="pulse_fill_color",
                get_line_color="pulse_line_color",
                stroked=True,
                filled=True,
                line_width_min_pixels=2,
                pickable=False,
            )
        )

    layers.append(
        pdk.Layer(
            "ColumnLayer",
            data=df_snapshot,
            get_position="[lon, lat]",
            get_elevation="elevation_meters",
            elevation_scale=1,
            radius=820,
            coverage=0.88,
            extruded=True,
            pickable=True,
            auto_highlight=True,
            get_fill_color="fill_color",
        )
    )

    center_lat = float(df_snapshot["lat"].mean()) if not df_snapshot.empty else 51.5074
    center_lon = float(df_snapshot["lon"].mean()) if not df_snapshot.empty else -0.1278

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=10.1,
        pitch=52,
        bearing=-16,
    )

    tooltip = {
        "html": (
            "<div style='font-family: Plus Jakarta Sans, sans-serif; padding: 6px 8px;'>"
            "<div style='font-size: 13px; font-weight: 700; color: #f8fafc;'>{borough} ({subregion})</div>"
            "<div style='font-size: 11px; color: #a5b4fc; margin-bottom: 4px;'>ACORN / Group: {acorn_group} · {hour_label}</div>"
            "<div style='font-size: 12px; color: #e2e8f0;'>Load: <b>{load_formatted}</b></div>"
            "<div style='font-size: 12px; color: #e2e8f0;'>Active Meters: <b>{household_count}</b></div>"
            "<div style='font-size: 12px; color: #fb7185;'>Stress: <b>{stress_level}</b> ({anomaly_events} flags · {anomaly_rate_pct}%)</div>"
            "</div>"
        ),
        "style": {
            "backgroundColor": "#0c0d1b",
            "border": "1px solid rgba(139, 92, 246, 0.55)",
            "borderRadius": "10px",
            "color": "#f8fafc",
        },
    }

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip=tooltip,
    )


def create_zone_stress_bar_chart(
    df_snapshot: pd.DataFrame,
    selected_hour: int,
    metric_col: str = "avg_kwh"
) -> go.Figure:
    """Renders a companion horizontal bar ranking London zones at the selected hour."""
    ordered = df_snapshot.sort_values(metric_col, ascending=True)
    color_map = {
        "NORMAL": COLOR_PRIMARY_LIGHT,
        "ELEVATED": COLOR_WARNING,
        "CRITICAL": COLOR_ALERT,
    }
    fig = px.bar(
        ordered,
        x=metric_col,
        y="borough",
        color="stress_level",
        orientation="h",
        color_discrete_map=color_map,
        hover_data=["acorn_group", "household_count", "anomaly_events", "anomaly_rate_pct"],
        template=CHART_THEME,
    )
    fig.update_traces(marker_line_width=0)
    x_label = "Total Zone Load (kWh)" if metric_col == "total_kwh" else "Avg Interval Load (kWh)"
    _apply_saas_layout(
        fig,
        title=f"London Zone Load & Stress Ranking · {int(selected_hour):02d}:00",
        x_title=x_label,
        y_title="London Borough / District",
        hovermode="y unified",
        height=460,
    )
    return fig


def create_calendar_heatmap_chart(
    df_daily: pd.DataFrame,
    metric_col: str = "peak_half_hour_kwh",
    selected_year: str = "All Years",
) -> go.Figure:
    """
    Renders a GitHub-style multi-year calendar heatmap grid colored by daily peak
    or total intensity so winter cold snaps and seasonal surges stand out visually.
    """
    df = df_daily.copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["year"] = df["dt"].dt.year

    if selected_year != "All Years":
        df = df[df["year"] == int(selected_year)]

    years = sorted(df["year"].unique().tolist())
    if not years:
        fig = go.Figure()
        _apply_saas_layout(fig, title="Multi-Year Calendar Heatmap")
        return fig

    n_years = len(years)
    fig = make_subplots(
        rows=n_years,
        cols=1,
        subplot_titles=[f"Year {yr}" for yr in years],
        vertical_spacing=max(0.08, 0.22 / max(n_years, 1)),
    )

    cal_colorscale = [
        [0.0, "#111226"],
        [0.25, "#312e81"],
        [0.50, "#6366f1"],
        [0.75, "#a78bfa"],
        [0.90, "#f472b6"],
        [1.0, "#fb7185"],
    ]

    z_min = float(df[metric_col].min())
    z_max = max(float(df[metric_col].max()), z_min + 1e-6)
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    metric_label = {
        "peak_half_hour_kwh": "Peak Half-Hour (kWh)",
        "total_kwh": "Daily Total (kWh)",
        "avg_kwh": "Daily Mean (kWh)",
    }.get(metric_col, metric_col)

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for row_idx, yr in enumerate(years, start=1):
        yr_start = pd.Timestamp(year=yr, month=1, day=1)
        yr_end = pd.Timestamp(year=yr, month=12, day=31)
        all_days = pd.date_range(yr_start, yr_end, freq="D")
        start_dow = yr_start.dayofweek  # 0=Mon..6=Sun

        grid_df = pd.DataFrame({"dt": all_days})
        grid_df["dow"] = grid_df["dt"].dt.dayofweek
        grid_df["week_col"] = ((grid_df["dt"] - yr_start).dt.days + start_dow) // 7
        select_cols = list(dict.fromkeys(["dt", metric_col, "total_kwh", "active_households"]))
        select_cols = [c for c in select_cols if c in df.columns]
        grid_df = pd.merge(
            grid_df,
            df[df["year"] == yr][select_cols],
            on="dt",
            how="left",
        )

        max_col = int(grid_df["week_col"].max())
        z_mat = np.full((7, max_col + 1), np.nan)
        hover_mat = [["" for _ in range(max_col + 1)] for _ in range(7)]

        for _, r in grid_df.iterrows():
            d_row = int(r["dow"])
            w_col = int(r["week_col"])
            val = r[metric_col]
            if pd.notna(val):
                z_mat[d_row, w_col] = float(val)
                hh_cnt = int(r["active_households"]) if "active_households" in grid_df.columns and pd.notna(r["active_households"]) else 0
                tot_v = float(r["total_kwh"]) if "total_kwh" in grid_df.columns and pd.notna(r["total_kwh"]) else float(val)
                hover_mat[d_row][w_col] = (
                    f"<b>{r['dt'].strftime('%Y-%m-%d')} ({day_labels[d_row]})</b><br>"
                    f"{metric_label}: <b>{float(val):,.3f} kWh</b><br>"
                    f"Daily Total: {tot_v:,.1f} kWh · Meters: {hh_cnt}"
                )

        # Month tick positions along week columns
        month_tick_vals = []
        month_tick_text = []
        for m in range(1, 13):
            first_day = pd.Timestamp(year=yr, month=m, day=1)
            w_c = ((first_day - yr_start).days + start_dow) // 7
            month_tick_vals.append(w_c)
            month_tick_text.append(month_names[m - 1])

        fig.add_trace(
            go.Heatmap(
                z=z_mat,
                x=list(range(max_col + 1)),
                y=day_labels,
                text=hover_mat,
                hoverinfo="text",
                hoverongaps=False,
                colorscale=cal_colorscale,
                zmin=z_min,
                zmax=z_max,
                xgap=3,
                ygap=3,
                showscale=(row_idx == 1),
                colorbar=dict(
                    title=dict(text="kWh", font=dict(color="#cbd5e1", size=11)),
                    tickfont=dict(color="#94a3b8", size=10),
                    thickness=12,
                    len=0.7,
                ),
            ),
            row=row_idx,
            col=1,
        )

        fig.update_xaxes(
            tickmode="array",
            tickvals=month_tick_vals,
            ticktext=month_tick_text,
            showgrid=False,
            zeroline=False,
            tickfont=dict(color=TEXT_MUTED, size=11),
            row=row_idx,
            col=1,
        )
        fig.update_yaxes(
            autorange="reversed",
            showgrid=False,
            zeroline=False,
            tickfont=dict(color=TEXT_MUTED, size=10),
            row=row_idx,
            col=1,
        )

    height = max(250, 175 * n_years + 90)
    fig.update_layout(
        template=CHART_THEME,
        title=dict(
            text=f"<b>Multi-Year Energy Calendar Heatmap ({metric_label})</b>",
            font=dict(family=FONT_FAMILY, size=16, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        font=dict(family=FONT_FAMILY, size=12, color="#cbd5e1"),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor="rgba(6, 6, 13, 0.85)",
        margin=dict(l=48, r=35, t=65, b=30),
        height=height,
    )
    for ann in fig.layout.annotations:
        ann.font.color = "#c4b5fd"
        ann.font.size = 13
    return fig


def create_polar_clock_chart(
    series_dict: Dict[str, pd.DataFrame],
    title: str = "24-Hour Radial Polar Clock",
    metric_col: str = "avg_kwh",
) -> go.Figure:
    """
    Renders overlapping 24-hour radial polar shapes (e.g. Winter vs Summer,
    Weekday vs Weekend, or Household A vs Household B) in a true 24h clock layout.
    """
    fig = go.Figure()
    hours = list(range(24))
    theta_labels = [f"{h:02d}:00" for h in hours] + ["00:00"]

    palette = [
        ("#a78bfa", "rgba(167, 139, 250, 0.22)"),
        ("#38bdf8", "rgba(56, 189, 248, 0.20)"),
        ("#fb7185", "rgba(251, 113, 133, 0.18)"),
        ("#34d399", "rgba(52, 211, 153, 0.18)"),
    ]

    for idx, (label, df_sub) in enumerate(series_dict.items()):
        if df_sub is None or df_sub.empty:
            continue
        vals = (
            df_sub.groupby("hour")[metric_col]
            .mean()
            .reindex(hours)
            .ffill()
            .bfill()
            .fillna(0.0)
            .tolist()
        )
        r_closed = vals + [vals[0]]
        line_color, fill_color = palette[idx % len(palette)]

        fig.add_trace(
            go.Scatterpolar(
                r=r_closed,
                theta=theta_labels,
                fill="toself",
                fillcolor=fill_color,
                line=dict(color=line_color, width=2.8),
                marker=dict(size=5, color="#ffffff", line=dict(color=line_color, width=1.5)),
                name=label,
                hovertemplate=f"<b>{label}</b><br>Hour: %{{theta}}<br>Load: <b>%{{r:.4f}} kWh</b><extra></extra>",
            )
        )

    fig.update_layout(
        template=CHART_THEME,
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(family=FONT_FAMILY, size=16, color="#f8fafc"),
            x=0.01,
            xanchor="left",
        ),
        font=dict(family=FONT_FAMILY, size=12, color="#cbd5e1"),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        height=490,
        margin=dict(l=40, r=40, t=70, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color="#e2e8f0"),
        ),
        polar=dict(
            bgcolor="rgba(11, 12, 24, 0.65)",
            angularaxis=dict(
                direction="clockwise",
                rotation=90,
                gridcolor="rgba(139, 92, 246, 0.18)",
                linecolor="rgba(139, 92, 246, 0.30)",
                tickfont=dict(color="#cbd5e1", size=11),
            ),
            radialaxis=dict(
                gridcolor="rgba(139, 92, 246, 0.18)",
                linecolor="rgba(139, 92, 246, 0.25)",
                tickfont=dict(color=TEXT_MUTED, size=10),
                ticksuffix=" kWh",
            ),
        ),
    )
    return fig


def create_household_constellation_chart(
    df_constellation: pd.DataFrame,
    df_anomalies: Optional[pd.DataFrame] = None,
    color_by: str = "cluster_label",
    is_3d: bool = False,
) -> go.Figure:
    """
    Projects every household's 24-hour diurnal load profile into a 2D or 3D PCA starfield,
    colored by tariff, behavioral cluster, or anomaly count, highlighting extreme consumers.
    """
    df = df_constellation.copy()

    if df_anomalies is not None and not df_anomalies.empty and "household_id" in df_anomalies.columns:
        anom_agg = (
            df_anomalies.groupby("household_id", as_index=False)
            .agg(
                anomaly_count=("consumption_kwh", "count"),
                max_anomaly_score=("anomaly_score", "max") if "anomaly_score" in df_anomalies.columns else ("consumption_kwh", "count"),
            )
        )
        df = pd.merge(df, anom_agg, on="household_id", how="left")
        df["anomaly_count"] = df["anomaly_count"].fillna(0).astype(int)
    else:
        df["anomaly_count"] = 0

    hover_text = [
        (
            f"<b>{r['household_id']}</b><br>"
            f"Tariff: {r['tariff_type']} · Cluster: {r['cluster_label']}<br>"
            f"Total: {r['total_kwh']:,.1f} kWh · Avg: {r['avg_kwh']:.4f} kWh<br>"
            f"Peak: {r['max_kwh']:.2f} kWh · Anomalies: {int(r['anomaly_count'])}"
        )
        for _, r in df.iterrows()
    ]
    df["hover_text"] = hover_text

    color_discrete = {
        "Std": COLOR_SECONDARY,
        "ToU": COLOR_PRIMARY_LIGHT,
        "Custom": COLOR_PRIMARY_LIGHT,
        "Low Baseload": "#38bdf8",
        "Moderate Diurnal": "#6366f1",
        "Active Evening": "#a78bfa",
        "High-Demand Outlier": "#fb7185",
        "Standard Baseload": "#38bdf8",
        "High-Demand": "#fb7185",
        "Single Meter": "#a78bfa",
    }

    sizes = np.clip(8.0 + (df["avg_kwh"] / max(float(df["avg_kwh"].max()), 1e-6)) * 16.0, 7.0, 24.0)
    df["marker_size"] = sizes

    fig = go.Figure()

    if color_by == "anomaly_count":
        color_vals = df["anomaly_count"].values
        if is_3d:
            fig.add_trace(
                go.Scatter3d(
                    x=df["pca_1"],
                    y=df["pca_2"],
                    z=df["pca_3"],
                    mode="markers",
                    text=df["hover_text"],
                    hoverinfo="text",
                    marker=dict(
                        size=sizes * 0.65,
                        color=color_vals,
                        colorscale=[[0.0, "#4338ca"], [0.5, "#fbbf24"], [1.0, "#fb7185"]],
                        colorbar=dict(title="Anomalies"),
                        opacity=0.88,
                        line=dict(color="rgba(255,255,255,0.25)", width=0.8),
                    ),
                    name="Households",
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=df["pca_1"],
                    y=df["pca_2"],
                    mode="markers",
                    text=df["hover_text"],
                    hoverinfo="text",
                    marker=dict(
                        size=sizes,
                        color=color_vals,
                        colorscale=[[0.0, "#4338ca"], [0.5, "#fbbf24"], [1.0, "#fb7185"]],
                        colorbar=dict(title="Anomalies"),
                        opacity=0.88,
                        line=dict(color="rgba(255,255,255,0.25)", width=1),
                    ),
                    name="Households",
                )
            )
    else:
        groups = df[color_by].astype(str).unique().tolist()
        fallback_palette = [COLOR_PRIMARY_LIGHT, COLOR_SECONDARY, COLOR_WARNING, COLOR_ALERT, COLOR_SUCCESS]
        for idx, grp in enumerate(groups):
            sub = df[df[color_by].astype(str) == grp]
            col_hex = color_discrete.get(grp, fallback_palette[idx % len(fallback_palette)])
            if is_3d:
                fig.add_trace(
                    go.Scatter3d(
                        x=sub["pca_1"],
                        y=sub["pca_2"],
                        z=sub["pca_3"],
                        mode="markers",
                        text=sub["hover_text"],
                        hoverinfo="text",
                        marker=dict(
                            size=sub["marker_size"] * 0.65,
                            color=col_hex,
                            opacity=0.88,
                            line=dict(color="rgba(255,255,255,0.25)", width=0.8),
                        ),
                        name=grp,
                    )
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=sub["pca_1"],
                        y=sub["pca_2"],
                        mode="markers",
                        text=sub["hover_text"],
                        hoverinfo="text",
                        marker=dict(
                            size=sub["marker_size"],
                            color=col_hex,
                            opacity=0.86,
                            line=dict(color="rgba(255,255,255,0.25)", width=1),
                        ),
                        name=grp,
                    )
                )

    # Highlight extreme consumers outside the main cloud
    outliers = df[df["is_extreme_consumer"] == True]
    if not outliers.empty:
        if is_3d:
            fig.add_trace(
                go.Scatter3d(
                    x=outliers["pca_1"],
                    y=outliers["pca_2"],
                    z=outliers["pca_3"],
                    mode="markers",
                    text=outliers["hover_text"],
                    hoverinfo="text",
                    marker=dict(
                        size=9,
                        color="rgba(0,0,0,0)",
                        symbol="diamond-open",
                        line=dict(color="#ffffff", width=2),
                    ),
                    name="Extreme Outliers",
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=outliers["pca_1"],
                    y=outliers["pca_2"],
                    mode="markers",
                    text=outliers["hover_text"],
                    hoverinfo="text",
                    marker=dict(
                        size=outliers["marker_size"] + 6,
                        color="rgba(0,0,0,0)",
                        symbol="circle-open",
                        line=dict(color="#fb7185", width=2),
                    ),
                    name="Extreme Outliers",
                )
            )

    if is_3d:
        fig.update_layout(
            template=CHART_THEME,
            title=dict(
                text="<b>3D Household Energy Constellation (PCA Load Profiles)</b>",
                font=dict(family=FONT_FAMILY, size=16, color="#f8fafc"),
                x=0.01,
                xanchor="left",
            ),
            font=dict(family=FONT_FAMILY, size=12, color="#cbd5e1"),
            paper_bgcolor=BG_COLOR,
            plot_bgcolor=BG_COLOR,
            height=540,
            margin=dict(l=10, r=10, t=55, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
            scene=dict(
                bgcolor="rgba(6, 6, 13, 0)",
                xaxis=dict(title="PCA Component 1 (Load Magnitude)", gridcolor="rgba(139, 92, 246, 0.20)", backgroundcolor="rgba(11, 12, 24, 0.55)", showbackground=True),
                yaxis=dict(title="PCA Component 2 (Peak Timing)", gridcolor="rgba(139, 92, 246, 0.20)", backgroundcolor="rgba(11, 12, 24, 0.55)", showbackground=True),
                zaxis=dict(title="PCA Component 3 (Shape Variance)", gridcolor="rgba(139, 92, 246, 0.20)", backgroundcolor="rgba(11, 12, 24, 0.55)", showbackground=True),
            ),
        )
    else:
        _apply_saas_layout(
            fig,
            title="2D Household Energy Constellation (PCA Diurnal Starfield)",
            x_title="PCA Component 1 (Overall Load Magnitude)",
            y_title="PCA Component 2 (Morning vs Evening Shape)",
            hovermode="closest",
            height=500,
        )
    return fig


def create_energy_flow_sankey_chart(df_flow: pd.DataFrame) -> go.Figure:
    """
    Renders a glowing 3-stage Energy-Flow Sankey tracing total grid kWh from
    Tariff Type -> Time-of-Day Band -> Consumption Tier.
    """
    df = df_flow[df_flow["total_kwh"] > 0].copy()
    if df.empty:
        fig = go.Figure()
        _apply_saas_layout(fig, title="Grid Energy-Flow Sankey")
        return fig

    tariffs = sorted(df["tariff_type"].astype(str).unique().tolist())
    band_order = ["Off-Peak (23:00-06:59)", "Shoulder (07:00-16:59)", "Peak (17:00-22:59)"]
    bands = [b for b in band_order if b in df["time_band"].values] + [
        b for b in df["time_band"].unique() if b not in band_order
    ]
    tier_order = ["Low", "Medium", "High", "Anomalous"]
    tiers = [t for t in tier_order if t in df["consumption_tier"].values] + [
        t for t in df["consumption_tier"].unique() if t not in tier_order
    ]

    nodes = tariffs + bands + tiers
    node_idx = {name: i for i, name in enumerate(nodes)}

    node_color_map = {
        "Std (Flat Rate)": "#38bdf8",
        "dToU (Dynamic)": "#a78bfa",
        "Off-Peak (23:00-06:59)": "#4f46e5",
        "Shoulder (07:00-16:59)": "#8b5cf6",
        "Peak (17:00-22:59)": "#fbbf24",
        "Low": "#34d399",
        "Medium": "#38bdf8",
        "High": "#c084fc",
        "Anomalous": "#fb7185",
    }
    node_colors = [node_color_map.get(n, "#a78bfa") for n in nodes]

    def _hex_to_rgba(hex_color: str, alpha: float = 0.36) -> str:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r}, {g}, {b}, {alpha})"

    sources, targets, values, link_colors = [], [], [], []

    # Stage 1: Tariff -> Time Band
    s1 = df.groupby(["tariff_type", "time_band"], as_index=False)["total_kwh"].sum()
    for _, row in s1.iterrows():
        src, tgt, val = str(row["tariff_type"]), str(row["time_band"]), float(row["total_kwh"])
        if val > 0:
            sources.append(node_idx[src])
            targets.append(node_idx[tgt])
            values.append(val)
            link_colors.append(_hex_to_rgba(node_color_map.get(tgt, "#8b5cf6"), 0.35))

    # Stage 2: Time Band -> Consumption Tier
    s2 = df.groupby(["time_band", "consumption_tier"], as_index=False)["total_kwh"].sum()
    for _, row in s2.iterrows():
        src, tgt, val = str(row["time_band"]), str(row["consumption_tier"]), float(row["total_kwh"])
        if val > 0:
            sources.append(node_idx[src])
            targets.append(node_idx[tgt])
            values.append(val)
            alpha = 0.55 if tgt == "Anomalous" else 0.35
            link_colors.append(_hex_to_rgba(node_color_map.get(tgt, "#a78bfa"), alpha))

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18,
                    thickness=20,
                    line=dict(color="rgba(255, 255, 255, 0.25)", width=1),
                    label=nodes,
                    color=node_colors,
                    hovertemplate="<b>%{label}</b><br>Total Throughput: <b>%{value:,.1f} kWh</b><extra></extra>",
                ),
                link=dict(
                    source=sources,
                    target=targets,
                    value=values,
                    color=link_colors,
                    hovertemplate="%{source.label} → %{target.label}<br>Energy Flow: <b>%{value:,.1f} kWh</b><extra></extra>",
                ),
            )
        ]
    )
    _apply_saas_layout(
        fig,
        title="Glowing Grid Energy-Flow Sankey (Tariff → Time Band → Consumption Tier)",
        height=490,
        margin=dict(l=20, r=20, t=60, b=20),
        hovermode="closest",
    )
    return fig


def create_stress_gauge_chart(
    title: str,
    value: float,
    reference: float,
    min_val: float = 0.0,
    max_val: float = 130.0,
    suffix: str = "%",
    warn_thresh: float = 75.0,
    crit_thresh: float = 95.0,
) -> go.Figure:
    """Renders a neon Midnight Obsidian speedometer gauge for live transformer stress KPIs."""
    if value >= crit_thresh:
        bar_color = COLOR_ALERT
    elif value >= warn_thresh:
        bar_color = COLOR_WARNING
    else:
        bar_color = COLOR_PRIMARY_LIGHT

    gauge_max = max(max_val, value * 1.12, crit_thresh * 1.08)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=value,
            number=dict(suffix=suffix, font=dict(family=FONT_FAMILY, size=28, color="#ffffff")),
            delta=dict(
                reference=reference,
                increasing=dict(color=COLOR_ALERT),
                decreasing=dict(color=COLOR_SUCCESS),
                valueformat=".1f" if suffix == "%" else ".2f",
            ),
            title=dict(text=f"<b>{title}</b>", font=dict(family=FONT_FAMILY, size=14, color="#cbd5e1")),
            gauge=dict(
                axis=dict(range=[min_val, gauge_max], tickcolor="#94a3b8", tickfont=dict(color="#94a3b8", size=10)),
                bar=dict(color=bar_color, thickness=0.32),
                bgcolor="rgba(11, 12, 24, 0.9)",
                borderwidth=1,
                bordercolor="rgba(139, 92, 246, 0.35)",
                steps=[
                    dict(range=[min_val, warn_thresh], color="rgba(52, 211, 153, 0.14)"),
                    dict(range=[warn_thresh, crit_thresh], color="rgba(251, 191, 36, 0.16)"),
                    dict(range=[crit_thresh, gauge_max], color="rgba(251, 46, 99, 0.22)"),
                ],
                threshold=dict(
                    line=dict(color="#ffffff", width=2.5),
                    thickness=0.78,
                    value=crit_thresh,
                ),
            ),
        )
    )
    fig.update_layout(
        template=CHART_THEME,
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        height=275,
        margin=dict(l=22, r=22, t=48, b=18),
        font=dict(family=FONT_FAMILY, color="#cbd5e1"),
    )
    return fig


def create_cockpit_simulation_curve_chart(
    sim_df: pd.DataFrame,
    curve_source: str = "24-Hour Projection",
) -> go.Figure:
    """Renders simulated 24-hour stress curve vs baseline and transformer rated limit."""
    fig = go.Figure()
    is_overloaded = bool((sim_df["simulated_kwh"] > sim_df["rated_capacity_kwh"]).any())
    sim_color = COLOR_ALERT if is_overloaded else COLOR_PRIMARY_LIGHT
    sim_fill = "rgba(251, 113, 133, 0.18)" if is_overloaded else "rgba(139, 92, 246, 0.20)"

    fig.add_trace(
        go.Scatter(
            x=sim_df["hour"],
            y=sim_df["baseline_kwh"],
            mode="lines",
            line=dict(color="#64748b", width=2, dash="dot", shape="spline"),
            name="Baseline Load",
            hovertemplate="Hour %{x}:00<br>Baseline: <b>%{y:,.2f} kWh</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_df["hour"],
            y=sim_df["simulated_kwh"],
            mode="lines+markers",
            fill="tozeroy",
            fillcolor=sim_fill,
            line=dict(color=sim_color, width=3, shape="spline"),
            marker=dict(size=6, color="#ffffff", line=dict(color=sim_color, width=2)),
            name="Simulated Stress Load",
            hovertemplate="Hour %{x}:00<br>Simulated: <b>%{y:,.2f} kWh</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sim_df["hour"],
            y=sim_df["rated_capacity_kwh"],
            mode="lines",
            line=dict(color=COLOR_WARNING, width=2, dash="dash"),
            name="Transformer Rated Limit",
            hovertemplate="Hour %{x}:00<br>Rated Limit: <b>%{y:,.2f} kWh</b><extra></extra>",
        )
    )

    _apply_saas_layout(
        fig,
        title=f"Live 24-Hour Stress Curve vs Transformer Limit ({curve_source})",
        x_title="Hour of Day (0 - 23)",
        y_title="Grid Load (kWh)",
        height=390,
    )
    fig.update_xaxes(dtick=1)
    return fig

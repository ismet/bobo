"""ECharts chart generation for generation-vs-price visualisation."""

import pandas as pd
import streamlit as st
from streamlit_echarts import st_echarts

_GRAN_OPTIONS = ["Hourly", "Daily", "Weekly", "Monthly"]
_GRAN_FREQ = {"Hourly": None, "Daily": "D", "Weekly": "W-MON", "Monthly": "ME"}
_GRAN_X_FORMAT = {
    "Hourly": "%b %d, %H:00",
    "Daily": "%b %d, %Y",
    "Weekly": "%b %d, %Y",
    "Monthly": "%b %Y",
}
_GRAN_TT_FORMAT = {
    "Hourly": "%b %d, %Y %H:00",
    "Daily": "%b %d, %Y",
    "Weekly": "Week of %b %d, %Y",
    "Monthly": "%b %Y",
}
_GRAN_GEN_UNIT = {
    "Hourly": "MWh",
    "Daily": "MWh/day",
    "Weekly": "MWh/week",
    "Monthly": "MWh/month",
}
_GRAN_PRICE_UNIT = {
    "Hourly": "€/MWh",
    "Daily": "avg €/MWh",
    "Weekly": "avg €/MWh",
    "Monthly": "avg €/MWh",
}
_GEN_COLOR = "#1f77b4"
_PRICE_COLOR = "#d62728"


def _default_granularity(span_days: int) -> str:
    if span_days <= 7:
        return "Hourly"
    if span_days <= 120:
        return "Daily"
    if span_days <= 730:
        return "Weekly"
    return "Monthly"


def _aggregate_for_granularity(df_chart: pd.DataFrame, granularity: str) -> pd.DataFrame:
    freq = _GRAN_FREQ[granularity]
    if freq is None:
        return df_chart[["timestamp", "total", "price"]].copy()
    return (
        df_chart.set_index("timestamp")
        .resample(freq)
        .agg(total=("total", "sum"), price=("price", "mean"))
        .reset_index()
    )


def _build_chart(df_agg: pd.DataFrame, granularity: str) -> tuple[dict, bool]:
    """Return the ECharts option and whether price data is present."""
    gen_unit = _GRAN_GEN_UNIT[granularity]
    gen_label = f"Generation ({gen_unit})"
    price_unit = _GRAN_PRICE_UNIT[granularity]
    price_label = f"MCP ({price_unit})"

    labels = df_agg["timestamp"].dt.strftime(_GRAN_X_FORMAT[granularity]).tolist()
    gen_data = [None if pd.isna(v) else float(v) for v in df_agg["total"].round(2)]
    price_data = [None if pd.isna(v) else float(v) for v in df_agg["price"].round(2)]
    has_price = df_agg["price"].notna().any()

    stroke_width = 3.0 if granularity == "Hourly" else 2.5

    gen_series = {
        "name": gen_label,
        "type": "line",
        "data": gen_data,
        "itemStyle": {"color": _GEN_COLOR},
        "lineStyle": {"width": stroke_width},
        "smooth": True,
        "showSymbol": False,
        "yAxisIndex": 0,
    }
    if granularity == "Hourly":
        gen_series["areaStyle"] = {"opacity": 0.15, "color": _GEN_COLOR}
    series = [gen_series]

    if has_price:
        series.append(
            {
                "name": price_label,
                "type": "line",
                "data": price_data,
                "itemStyle": {"color": _PRICE_COLOR},
                # "lineStyle": {"width": stroke_width},
                "smooth": True,
                "showSymbol": False,
                "yAxisIndex": 1,
            }
        )

    option = {
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "cross"},
            "textStyle": {"fontSize": 13},
        },
        # "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "toolbox": {"feature": {"restore": {}}},
        "grid": {
            "left": "3%",
            "right": "4%",
            "bottom": "12%",
            "top": "14%",
            "containLabel": True,
        },
        "dataZoom": [
            # {"type": "inside", "xAxisIndex": 0},
            {"type": "slider", "xAxisIndex": 0},
        ],
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"rotate": 45, "fontSize": 12},
            "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}},
        },
        "yAxis": [
            {
                "type": "value",
                "name": gen_label,
                "nameTextStyle": {"fontSize": 13, "fontWeight": "bold", "color": _GEN_COLOR},
                "axisLabel": {"color": _GEN_COLOR, "fontSize": 12},
                "position": "left",
                "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}},
            },
        ],
        "series": series,
    }
    if has_price:
        option["yAxis"].append(
            {
                "type": "value",
                "name": price_label,
                "nameTextStyle": {"fontSize": 13, "fontWeight": "bold", "color": _PRICE_COLOR},
                "axisLabel": {"color": _PRICE_COLOR, "fontSize": 12},
                "position": "right",
                "splitLine": {"show": False},
            }
        )
    return option, has_price


def render_generation_price_chart(
    df_merged: pd.DataFrame, start_date, end_date
) -> None:
    """Render the generation-vs-price chart in Streamlit."""
    df_chart = (
        df_merged.rename(columns={"Date": "timestamp", "Generation": "total", "Price": "price"})
        .dropna(subset=["timestamp"])
        .sort_values("timestamp")
    )

    st.subheader("📈 Generation vs. Market Clearing Price")

    span_days = (df_chart["timestamp"].max() - df_chart["timestamp"].min()).days + 1
    default_gran = _default_granularity(span_days)

    # Use a key derived from the date range so that every time the range changes
    # Streamlit creates a new radio widget, which initialises to the computed
    # default granularity.  This avoids the session-state fight that happens
    # when we try to overwrite a keyed widget's value programmatically.
    granularity = st.radio(
        "Chart granularity",
        options=_GRAN_OPTIONS,
        index=_GRAN_OPTIONS.index(default_gran),
        key=f"granularity_{start_date.isoformat()}_{end_date.isoformat()}",
        horizontal=True,
        help="Aggregate hourly data into larger buckets for clearer trends over long periods.",
    )

    df_agg = _aggregate_for_granularity(df_chart, granularity)
    chart, has_price = _build_chart(df_agg, granularity)
    st_echarts(chart, height="600px")

"""Streamlit sidebar inputs and main-panel output for battery dispatch."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_echarts import st_echarts

from optimize import DispatchParams, DispatchResult, optimize


_RUN_KEY = "dispatch_last_result"
_RUN_PARAMS_KEY = "dispatch_last_params"
_SWEEP_KEY = "dispatch_sensitivity_sweep"
_SWEEP_FOR_PARAMS_KEY = "dispatch_sensitivity_for_params"


def render_sidebar(default_power: float = 10.0) -> tuple[DispatchParams, bool]:
    """Render the sidebar block; return the chosen params and a "run" flag."""
    st.sidebar.subheader("🔋 Battery Optimization")

    algorithm = st.sidebar.selectbox(
        "Algorithm",
        options=["LP", "DP", "MILP"],
        index=0,
        help=(
            "LP: continuous linear program (scipy HiGHS). "
            "DP: discretised SoC backward induction (NumPy). "
            "MILP: forbids simultaneous charge/discharge (PuLP + CBC)."
        ),
    )

    horizon_mode = st.sidebar.selectbox(
        "Horizon mode",
        options=["per-day", "joint"],
        index=0,
        help=(
            "Per-day: each calendar day solved independently with the same "
            "boundary SoC. Joint: one optimisation over the entire date range."
        ),
    )

    with st.sidebar.expander("Battery sizing", expanded=True):
        power_charge = st.number_input(
            "Charge power (MW)", min_value=0.0, value=default_power, step=1.0,
            key="power_charge",
        )
        power_discharge = st.number_input(
            "Discharge power (MW)", min_value=0.0, value=default_power, step=1.0,
            key="power_discharge",
        )
        capacity = st.number_input(
            "Energy capacity (MWh)", min_value=0.0, value=default_power * 2.0, step=1.0,
            key="capacity",
        )
        eta_c = st.slider(
            "Charge efficiency", min_value=0.50, max_value=1.00, value=0.95, step=0.01
        )
        eta_d = st.slider(
            "Discharge efficiency", min_value=0.50, max_value=1.00, value=0.95, step=0.01
        )
        soc_pct = st.slider(
            "Initial / boundary SoC (% of capacity)",
            min_value=0, max_value=100, value=50, step=5,
        )
        min_soc_pct = st.slider(
            "Minimum SoC (%)",
            min_value=0, max_value=100, value=0, step=5,
        )
        max_soc_pct = st.slider(
            "Maximum SoC (%)",
            min_value=0, max_value=100, value=100, step=5,
        )
        if min_soc_pct > max_soc_pct:
            st.sidebar.error("Minimum SoC must be ≤ Maximum SoC.")

    with st.sidebar.expander("Operation", expanded=True):
        allow_grid_charge = st.checkbox("Allow charging from grid", value=False)
        # allow_curtailment = st.checkbox("Allow generation curtailment", value=False)
        cap_enable = st.checkbox("Limit grid export (MW)", value=True)
        export_cap = st.number_input(
            "Export cap (MW, symmetric)",
            min_value=0.0,
            value=default_power,
            step=1.0,
            disabled=not cap_enable,
            key="export_cap",
        )

    with st.sidebar.expander("💰 Cost & Financing", expanded=True):
        unit_capex = st.number_input(
            "Unit CAPEX (€/kWh)",
            min_value=0.0,
            value=180.0,
            step=10.0,
            help="Initial battery cost (Li-ion BOS-included).",
            key="fin_unit_capex",
        )
        fixed_opex = st.number_input(
            "Fixed OPEX (€/MW/yr)",
            min_value=0.0,
            value=12000.0,
            step=1000.0,
            help="Annual operations, maintenance, and insurance.",
            key="fin_fixed_opex",
        )
        interest_rate = st.number_input(
            "Interest Rate / WACC (%)",
            min_value=0.0,
            value=16.0,
            step=0.5,
            help="Discount rate for NPV and annualized cost (CRF) calculations.",
            key="fin_interest_rate",
        )
        project_lifetime = st.number_input(
            "Project Lifetime (Years)",
            min_value=1,
            value=20,
            step=1,
            help="Financial modeling horizon (e.g., 20 years).",
            key="fin_project_lifetime",
        )

    with st.sidebar.expander("Degradation", expanded=True):
        wear_cost = st.number_input(
            "Wear Cost (€/MWh)",
            min_value=0.0,
            value=10.0,
            step=1.0,
            help="Cost penalty for dispatching, preventing unprofitable micro-cycling.",
            key="deg_wear_cost",
        )
        year1_fade = st.number_input(
            "Year-1 fade (%)",
            min_value=0.0,
            max_value=100.0,
            value=2.5,
            step=0.1,
            help="Calendar capacity fade during the first year of operation.",
            key="deg_year1_fade",
        )
        long_term_fade = st.number_input(
            "Long-term fade (%/yr)",
            min_value=0.0,
            max_value=100.0,
            value=1.5,
            step=0.1,
            help="Annual calendar fade after year 1.",
            key="deg_long_term_fade",
        )
        eol_retention = st.number_input(
            "End-of-Life retention (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=1.0,
            help="Minimum remaining usable capacity at end of project life.",
            key="deg_eol_retention",
        )

    with st.sidebar.expander(
        "Algorithm options", expanded=algorithm in ("DP", "MILP")
    ):
        dp_steps = st.number_input(
            "DP: SoC discretisation steps",
            min_value=2, max_value=1001, value=101, step=10,
            disabled=(algorithm != "DP"),
        )
        milp_cycle_enable = st.checkbox(
            "MILP: limit cycles per window",
            value=False,
            disabled=(algorithm != "MILP"),
        )
        milp_cycles = st.number_input(
            "MILP: max full cycles per window",
            min_value=0.0, value=1.0, step=0.5,
            disabled=(algorithm != "MILP" or not milp_cycle_enable),
        )

    run_clicked = st.sidebar.button(
        "▶ Run optimization",
        width='stretch',
        help="Solve the dispatch problem with the parameters above.",
    )

    params = DispatchParams(
        algorithm=algorithm,
        power_charge_mw=float(power_charge),
        power_discharge_mw=float(power_discharge),
        capacity_mwh=float(capacity),
        eta_charge=float(eta_c),
        eta_discharge=float(eta_d),
        initial_soc_pct=float(soc_pct),
        min_soc_pct=float(min_soc_pct),
        max_soc_pct=float(max_soc_pct),
        allow_grid_charge=bool(allow_grid_charge),
        allow_curtailment=False,    #bool(allow_curtailment),
        export_cap_mw=float(export_cap) if cap_enable else None,
        horizon_mode=horizon_mode,
        dp_soc_steps=int(dp_steps),
        milp_max_cycles=float(milp_cycles) if milp_cycle_enable else None,
        wear_cost_eur_per_mwh=float(wear_cost),
        year1_fade_pct=float(year1_fade),
        long_term_fade_pct_per_yr=float(long_term_fade),
        eol_retention_pct=float(eol_retention),
        unit_capex_eur_per_kwh=float(unit_capex),
        fixed_opex_eur_per_mw_yr=float(fixed_opex),
        interest_rate_pct=float(interest_rate),
        project_lifetime_years=int(project_lifetime),
    )
    return params, run_clicked


def _format_eur(value: float) -> str:
    return f"{value:,.0f} €"


def _ts_labels(schedule: pd.DataFrame) -> list[str]:
    return schedule["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist()


def _build_chart(schedule: pd.DataFrame) -> dict:
    """Two-panel ECharts option: SoC + price overlay, net export + price overlay."""
    labels = _ts_labels(schedule)
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "textStyle": {"fontSize": 13}},
        "grid": [
            {"left": "3%", "right": "4%", "top": "6%", "height": "40%", "containLabel": True},
            {"left": "3%", "right": "4%", "top": "54%", "height": "40%", "containLabel": True},
        ],
        "xAxis": [
            {"type": "category", "data": labels, "gridIndex": 0, "axisLabel": {"show": False}},
            {"type": "category", "data": labels, "gridIndex": 1, "axisLabel": {"rotate": 45, "fontSize": 11}},
        ],
        "yAxis": [
            {"name": "SoC (MWh)", "type": "value", "gridIndex": 0, "position": "left", "nameTextStyle": {"fontSize": 12, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
            {"name": "Price (€/MWh)", "type": "value", "gridIndex": 0, "position": "right", "nameTextStyle": {"fontSize": 12, "fontWeight": "bold"}, "splitLine": {"show": False}},
            {"name": "Net export (MWh)", "type": "value", "gridIndex": 1, "position": "left", "nameTextStyle": {"fontSize": 12, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
            {"name": "Price (€/MWh)", "type": "value", "gridIndex": 1, "position": "right", "nameTextStyle": {"fontSize": 12, "fontWeight": "bold"}, "splitLine": {"show": False}},
        ],
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "xAxisIndex": [0, 1], "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "SoC",
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": schedule["soc"].round(2).tolist(),
                "itemStyle": {"color": "#2ca02c"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
                "areaStyle": {"opacity": 0.15, "color": "#2ca02c"},
            },
            {
                "name": "Price",
                "type": "line",
                "xAxisIndex": 0,
                "yAxisIndex": 1,
                "data": schedule["price"].round(2).tolist(),
                "itemStyle": {"color": "#d62728"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
            },
            {
                "name": "Net export",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 2,
                "data": schedule["net_export"].round(2).tolist(),
                "itemStyle": {"color": "#1f77b4", "opacity": 0.6},
            },
            {
                "name": "Price",
                "type": "line",
                "xAxisIndex": 1,
                "yAxisIndex": 3,
                "data": schedule["price"].round(2).tolist(),
                "itemStyle": {"color": "#d62728"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
            },
        ],
    }


def _augment_with_baseline(schedule: pd.DataFrame) -> pd.DataFrame:
    """Add per-row baseline_revenue (price * generation) and uplift columns."""
    df = schedule.copy()
    df["baseline_revenue"] = df["price"] * df["generation"]
    df["uplift"] = df["revenue"] - df["baseline_revenue"]
    return df


def _build_daily_revenue_chart(schedule: pd.DataFrame) -> dict:
    """Stacked bars per day: baseline revenue + uplift = optimized revenue."""
    df = _augment_with_baseline(schedule)
    df["day"] = df["timestamp"].dt.floor("D")
    daily = df.groupby("day", as_index=False).agg(
        baseline_revenue=("baseline_revenue", "sum"),
        uplift=("uplift", "sum"),
    )
    labels = daily["day"].dt.strftime("%b %d").tolist()
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"rotate": 45, "fontSize": 12}},
        "yAxis": {"name": "Revenue (€)", "type": "value", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "Baseline revenue",
                "type": "bar",
                "stack": "total",
                "data": daily["baseline_revenue"].round(0).tolist(),
                "itemStyle": {"color": "#4c78a8"},
            },
            {
                "name": "Battery uplift",
                "type": "bar",
                "stack": "total",
                "data": daily["uplift"].round(0).tolist(),
                "itemStyle": {"color": "#54a24b"},
            },
        ],
    }


def _build_cumulative_uplift_chart(schedule: pd.DataFrame) -> dict:
    """Cumulative baseline / optimized / uplift over the period."""
    df = _augment_with_baseline(schedule).sort_values("timestamp")
    df["cum_baseline"] = df["baseline_revenue"].cumsum()
    df["cum_optimized"] = df["revenue"].cumsum()
    df["cum_uplift"] = df["uplift"].cumsum()
    labels = _ts_labels(df)
    return {
        "tooltip": {"trigger": "axis", "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 11}},
        "yAxis": {"name": "Cumulative revenue (€)", "type": "value", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "Cumulative baseline",
                "type": "line",
                "data": df["cum_baseline"].round(0).tolist(),
                "itemStyle": {"color": "#9aa0a6"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
            },
            {
                "name": "Cumulative optimized",
                "type": "line",
                "data": df["cum_optimized"].round(0).tolist(),
                "itemStyle": {"color": "#5c6bc0"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
            },
            {
                "name": "Cumulative uplift",
                "type": "line",
                "data": df["cum_uplift"].round(0).tolist(),
                "itemStyle": {"color": "#2ca02c"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
            },
        ],
    }


def _build_battery_behaviour_chart(schedule: pd.DataFrame) -> dict:
    """Hourly mirror-bar chart: discharge above zero, charge below."""
    df = schedule[["timestamp", "charge", "discharge"]].copy()
    labels = _ts_labels(df)
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 11}},
        "yAxis": {"name": "Battery flow (MWh)", "type": "value", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "Discharge (+)",
                "type": "bar",
                "data": df["discharge"].round(2).tolist(),
                "itemStyle": {"color": "#2ca02c"},
            },
            {
                "name": "Charge (−)",
                "type": "bar",
                "data": (-df["charge"]).round(2).tolist(),
                "itemStyle": {"color": "#d62728"},
            },
        ],
    }

def _build_battery_action_vs_price_chart(schedule: pd.DataFrame) -> dict:
    """Overlay battery charge / discharge bars on the spot-price line."""
    df = schedule[["timestamp", "price", "charge", "discharge"]].copy()
    labels = _ts_labels(df)
    avg_price = float(df["price"].mean()) if not df["price"].empty else 0.0
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 11}},
        "yAxis": [
            {
                "name": "Price (€/MWh)",
                "type": "value",
                "position": "left",
                "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"},
                "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}},
            },
            {
                "name": "Battery flow (MWh)",
                "type": "value",
                "position": "right",
                "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"},
                "splitLine": {"show": False},
            },
        ],
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "price €/MWh",
                "type": "line",
                "yAxisIndex": 0,
                "data": df["price"].round(2).tolist(),
                "itemStyle": {"color": "#ff7f0e"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
            },
            {
                "name": f"avg price €{avg_price:.1f}",
                "type": "line",
                "yAxisIndex": 0,
                "data": [round(avg_price, 2)] * len(labels),
                "itemStyle": {"color": "#9aa0a6"},
                "lineStyle": {"width": 1.5, "type": "dashed"},
                "showSymbol": False,
            },
            {
                "name": "discharge MWh",
                "type": "bar",
                "yAxisIndex": 1,
                "data": df["discharge"].round(2).tolist(),
                "itemStyle": {"color": "#2ca02c"},
            },
            {
                "name": "charge MWh",
                "type": "bar",
                "yAxisIndex": 1,
                "data": (-df["charge"]).round(2).tolist(),
                "itemStyle": {"color": "#d62728"},
            },
        ],
    }


def _build_hour_of_day_chart(schedule: pd.DataFrame) -> dict:
    """Average MWh charged vs. discharged at each hour-of-day, grouped bars + price line."""
    df = schedule[["timestamp", "charge", "discharge", "price"]].copy()
    df["hour"] = df["timestamp"].dt.hour
    agg = df.groupby("hour", as_index=False).agg(
        charge=("charge", "mean"),
        discharge=("discharge", "mean"),
        avg_price=("price", "mean"),
    )
    hours = agg["hour"].astype(str).tolist()
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": hours, "name": "Hour of day", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "axisLabel": {"fontSize": 12}},
        "yAxis": [
            {"name": "Avg MWh per hour", "type": "value", "position": "left", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
            {"name": "Avg price (€/MWh)", "type": "value", "position": "right", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": False}},
        ],
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "Avg charge",
                "type": "bar",
                "yAxisIndex": 0,
                "data": agg["charge"].round(2).tolist(),
                "itemStyle": {"color": "#d62728"},
            },
            {
                "name": "Avg discharge",
                "type": "bar",
                "yAxisIndex": 0,
                "data": agg["discharge"].round(2).tolist(),
                "itemStyle": {"color": "#2ca02c"},
            },
            {
                "name": "Avg price",
                "type": "line",
                "yAxisIndex": 1,
                "data": agg["avg_price"].round(2).tolist(),
                "itemStyle": {"color": "#ff7f0e"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
            },
        ],
    }


def _build_price_distribution_chart(schedule: pd.DataFrame) -> dict:
    """Stacked histogram: charge / idle / discharge hours by price bucket."""
    df = schedule[["price", "charge", "discharge"]].copy()
    df = df.dropna(subset=["price"])
    if df.empty:
        return {}

    prices = df["price"].astype(float)
    counts_all, edges = np.histogram(prices, bins=10)
    if len(edges) < 2:
        return {}

    df["bucket"] = pd.cut(df["price"], bins=edges, right=False, include_lowest=True)

    charge = pd.to_numeric(df["charge"], errors="coerce").fillna(0)
    discharge = pd.to_numeric(df["discharge"], errors="coerce").fillna(0)
    mask_charge = charge > 1e-9
    mask_discharge = discharge > 1e-9
    mask_both = mask_charge & mask_discharge

    df["action"] = "idle"
    df.loc[mask_both, "action"] = np.where(
        charge[mask_both] >= discharge[mask_both], "charge", "discharge"
    )
    df.loc[mask_charge & ~mask_both, "action"] = "charge"
    df.loc[mask_discharge & ~mask_both, "action"] = "discharge"

    pivot = (
        df.groupby(["bucket", "action"], observed=False)
        .size()
        .unstack(fill_value=0)
    )
    for col in ["charge", "idle", "discharge"]:
        if col not in pivot.columns:
            pivot[col] = 0

    labels = []
    for interval in pivot.index:
        if pd.isna(interval):
            labels.append("N/A")
        else:
            left, right = int(interval.left), int(interval.right)
            labels.append(f"{left}-{right}")

    return {
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "textStyle": {"fontSize": 13},
        },
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {
            "left": "3%",
            "right": "4%",
            "bottom": "15%",
            "top": "12%",
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "data": labels,
            "name": "Price bucket (€/MWh)",
            "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"},
            "axisLabel": {"fontSize": 11},
        },
        "yAxis": {
            "name": "Hours",
            "type": "value",
            "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"},
            "splitLine": {
                "show": True,
                "lineStyle": {"type": "dashed", "opacity": 0.3},
            },
        },
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {
                "type": "slider",
                "show": True,
                "textStyle": {"color": "#666"},
                "fillerColor": "rgba(167, 183, 204, 0.1)",
                "height": 22,
            }
        ],
        "series": [
            {
                "name": "charge",
                "type": "bar",
                "stack": "total",
                "data": pivot["charge"].round(2).tolist(),
                "itemStyle": {"color": "#e15759"},
            },
            {
                "name": "idle",
                "type": "bar",
                "stack": "total",
                "data": pivot["idle"].round(2).tolist(),
                "itemStyle": {"color": "#4e5a6b"},
            },
            {
                "name": "discharge",
                "type": "bar",
                "stack": "total",
                "data": pivot["discharge"].round(2).tolist(),
                "itemStyle": {"color": "#4ecdc4"},
            },
        ],
    }


def _build_price_duration_chart(schedule: pd.DataFrame) -> dict:
    """Sorted-descending price duration curve (price vs % of period)."""
    df = (
        schedule[["price"]]
        .dropna()
        .sort_values("price", ascending=False)
        .reset_index(drop=True)
    )
    n = max(len(df), 1)
    df["rank_pct"] = (df.index + 1) / n * 100.0
    return {
        "tooltip": {"trigger": "axis", "textStyle": {"fontSize": 13}},
        "grid": {"left": "3%", "right": "8%", "bottom": "10%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "value", "name": "% of period (sorted)", "min": 0, "max": 100, "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "yAxis": {"name": "Price (€/MWh)", "type": "value", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "orient": "vertical", "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "width": 22}
        ],
        "series": [
            {
                "name": "Price",
                "type": "line",
                "areaStyle": {"opacity": 0.5},
                "data": df[["rank_pct", "price"]].round(2).values.tolist(),
                "itemStyle": {"color": "#54a24b"},
                "lineStyle": {"width": 1.5},
                "showSymbol": False,
            }
        ],
    }


def _run_capacity_sweep(
    df_merged: pd.DataFrame, base_params: DispatchParams, n_points: int = 10
) -> pd.DataFrame:
    """Sweep energy capacity around the configured value, keep MW/MWh ratio constant.

    Always solves with LP for speed. Returns a frame with columns
    ``capacity_mwh / baseline_revenue / optimized_revenue / uplift / npv / lcos``.
    """
    base_cap = max(float(base_params.capacity_mwh), 1.0)
    grid = np.linspace(base_cap * 0.25, base_cap * 2.0, n_points)
    ratio_c = base_params.power_charge_mw / base_cap
    ratio_d = base_params.power_discharge_mw / base_cap
    rows: list[dict] = []
    for cap in grid:
        p = replace(
            base_params,
            algorithm="LP",
            capacity_mwh=float(cap),
            power_charge_mw=float(cap * ratio_c),
            power_discharge_mw=float(cap * ratio_d),
        )
        try:
            res = optimize(df_merged, p)
        except Exception:
            continue
        fin = _calc_financials(res, p)
        rows.append(
            {
                "capacity_mwh": float(cap),
                "baseline_revenue": res.baseline_revenue,
                "optimized_revenue": res.optimized_revenue,
                "uplift": res.uplift,
                "npv": fin["npv"],
                "lcos": fin["lcos"] if fin["lcos"] != float("inf") else None,
            }
        )
    return pd.DataFrame(rows)


def _build_sensitivity_chart(df: pd.DataFrame) -> dict:
    """Optimized revenue, uplift, and NPV vs. battery capacity (dual y-axis)."""
    return {
        "tooltip": {"trigger": "axis", "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "8%", "bottom": "10%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "value", "name": "Battery capacity (MWh)", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "yAxis": [
            {"name": "Revenue (€)", "type": "value", "position": "left", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
            {"name": "NPV (€)", "type": "value", "position": "right", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": False}},
        ],
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "orient": "vertical", "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "width": 22}
        ],
        "series": [
            {
                "name": "Optimized revenue",
                "type": "line",
                "yAxisIndex": 0,
                "data": df[["capacity_mwh", "optimized_revenue"]].round(0).values.tolist(),
                "itemStyle": {"color": "#4c78a8"},
                "lineStyle": {"width": 2},
                "symbol": "circle",
                "symbolSize": 6,
            },
            {
                "name": "Uplift",
                "type": "line",
                "yAxisIndex": 0,
                "data": df[["capacity_mwh", "uplift"]].round(0).values.tolist(),
                "itemStyle": {"color": "#2ca02c"},
                "lineStyle": {"width": 2},
                "symbol": "circle",
                "symbolSize": 6,
            },
            {
                "name": "NPV",
                "type": "line",
                "yAxisIndex": 1,
                "data": df[["capacity_mwh", "npv"]].round(0).values.tolist(),
                "itemStyle": {"color": "#e15759"},
                "lineStyle": {"width": 2, "type": "dashed"},
                "symbol": "circle",
                "symbolSize": 6,
            },
        ],
    }







def _calendar_fade_series(params: DispatchParams) -> list[float]:
    """Return capacity retention fraction for each project year (0-indexed)."""
    return [
        max(
            1.0
            - min(
                params.year1_fade_pct + params.long_term_fade_pct_per_yr * y,
                100.0 - params.eol_retention_pct,
            )
            / 100.0,
            params.eol_retention_pct / 100.0,
        )
        for y in range(params.project_lifetime_years)
    ]


def _build_calendar_fade_chart(params: DispatchParams) -> dict:
    """Line chart of capacity retention % over project lifetime."""
    retentions = _calendar_fade_series(params)
    years = list(range(1, len(retentions) + 1))
    data = [round(r * 100.0, 2) for r in retentions]
    return {
        "tooltip": {"trigger": "axis", "textStyle": {"fontSize": 13}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": [str(y) for y in years],
            "name": "Year",
            "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"},
            "axisLabel": {"fontSize": 12},
        },
        "yAxis": {
            "name": "Capacity retention (%)",
            "type": "value",
            "min": 0,
            "max": 100,
            "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"},
            "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}},
        },
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "Retention",
                "type": "line",
                "data": data,
                "itemStyle": {"color": "#e15759"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
                "areaStyle": {"opacity": 0.15, "color": "#e15759"},
                "markLine": {
                    "silent": True,
                    "data": [{"yAxis": params.eol_retention_pct, "name": "EOL floor"}],
                    "lineStyle": {"type": "dashed", "color": "#9aa0a6"},
                },
            }
        ],
    }


def _build_daily_degradation_chart(schedule: pd.DataFrame, params: DispatchParams) -> dict:
    """Daily stacked bar: wear cost + calendar amortisation = total degradation cost."""
    df = schedule.copy()
    df["day"] = df["timestamp"].dt.floor("D")
    daily = df.groupby("day", as_index=False).agg(
        discharge_mwh=("discharge", "sum"),
    )
    daily["wear_cost"] = daily["discharge_mwh"] * params.wear_cost_eur_per_mwh
    labels = daily["day"].dt.strftime("%b %d").tolist()
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"rotate": 45, "fontSize": 12}},
        "yAxis": {"name": "Degradation cost (€)", "type": "value", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "Wear cost",
                "type": "bar",
                "stack": "total",
                "data": daily["wear_cost"].round(0).tolist(),
                "itemStyle": {"color": "#e15759"},
            },
        ],
    }

def _calc_financials(result: DispatchResult, params: DispatchParams) -> dict:
    """Calculate financial metrics for the battery project."""
    capacity_mwh = float(params.capacity_mwh)
    power_mw = float(params.power_discharge_mw)

    capex = capacity_mwh * 1000.0 * params.unit_capex_eur_per_kwh
    annual_opex = power_mw * params.fixed_opex_eur_per_mw_yr

    if result.schedule.empty:
        n_days = 1.0
        annual_revenue = 0.0
        annual_discharge = 0.0
    else:
        ts = pd.to_datetime(result.schedule["timestamp"])
        n_days = max((ts.max() - ts.min()).total_seconds() / 86400.0, 1.0)
        annual_revenue = result.optimized_revenue * 365.25 / n_days
        annual_discharge = float(result.schedule["discharge"].sum()) * 365.25 / n_days

    # Scale by average capacity retention over project life (calendar fade).
    retentions = []
    for y in range(params.project_lifetime_years):
        fade = params.year1_fade_pct + params.long_term_fade_pct_per_yr * y
        fade = min(fade, 100.0 - params.eol_retention_pct)
        retentions.append(max(1.0 - fade / 100.0, params.eol_retention_pct / 100.0))
    avg_retention = sum(retentions) / len(retentions) if retentions else 1.0
    annual_revenue *= avg_retention
    annual_discharge *= avg_retention

    r = params.interest_rate_pct / 100.0
    T = int(params.project_lifetime_years)

    if r == 0.0:
        annuity_factor = float(T)
        crf = 1.0 / float(T)
    else:
        annuity_factor = (1.0 - (1.0 + r) ** (-T)) / r
        crf = r / (1.0 - (1.0 + r) ** (-T))

    annual_wear_cost = annual_discharge * params.wear_cost_eur_per_mwh
    annual_calendar_cost = (
        annual_discharge * params.degradation_cost_per_mwh - annual_wear_cost
        if annual_discharge > 0 else 0.0
    )
    annual_net_cash_flow = annual_revenue - annual_opex - annual_wear_cost - annual_calendar_cost

    npv = -capex + annual_net_cash_flow * annuity_factor
    ac = capex * crf + annual_opex + annual_wear_cost + annual_calendar_cost

    if annual_discharge > 0:
        lcos = ac / annual_discharge
    else:
        lcos = float("inf")

    # IRR
    irr = None
    if annual_net_cash_flow > 0 and capex > 0:
        def _npv_rate(rate: float) -> float:
            if rate <= 0.0:
                return -capex + annual_net_cash_flow * T
            af = (1.0 - (1.0 + rate) ** (-T)) / rate
            return -capex + annual_net_cash_flow * af

        npv_at_zero = _npv_rate(0.0)
        if npv_at_zero > 0:
            upper = max(r, 0.5)
            while _npv_rate(upper) > 0 and upper < 100.0:
                upper *= 2.0
            if _npv_rate(upper) <= 0:
                try:
                    from scipy.optimize import brentq
                    irr = brentq(_npv_rate, 0.0, upper)
                except Exception:
                    irr = None

    payback = capex / annual_net_cash_flow if annual_net_cash_flow > 0 else float("inf")

    return {
        "capex": capex,
        "annual_opex": annual_opex,
        "annual_revenue": annual_revenue,
        "annual_discharge": annual_discharge,
        "annual_wear_cost": annual_wear_cost,
        "annual_calendar_cost": annual_calendar_cost,
        "annual_net_cash_flow": annual_net_cash_flow,
        "avg_retention": avg_retention,
        "npv": npv,
        "irr": irr,
        "payback": payback,
        "ac": ac,
        "lcos": lcos,
        "crf": crf,
        "annuity_factor": annuity_factor,
        "n_days": n_days,
        "r": r,
        "T": T,
    }


def _lcos_sensitivity(result: DispatchResult, params: DispatchParams) -> pd.DataFrame:
    """Tornado-style LCOS sensitivity: vary one parameter at a time."""
    variations = [-0.2, -0.1, 0.0, 0.1, 0.2]

    rows: list[dict] = []
    for param_name, field_name, base_value in [
        ("Unit CAPEX", "unit_capex_eur_per_kwh", params.unit_capex_eur_per_kwh),
        ("Fixed OPEX", "fixed_opex_eur_per_mw_yr", params.fixed_opex_eur_per_mw_yr),
        ("Interest Rate", "interest_rate_pct", params.interest_rate_pct),
        ("Wear Cost", "wear_cost_eur_per_mwh", params.wear_cost_eur_per_mwh),
        ("Year-1 Fade", "year1_fade_pct", params.year1_fade_pct),
    ]:
        for delta in variations:
            new_value = base_value * (1.0 + delta)
            p = replace(params, **{field_name: new_value})
            fin = _calc_financials(result, p)
            rows.append({
                "Parameter": param_name,
                "Variation": f"{delta*100:+.0f}%",
                "Value": new_value,
                "LCOS (€/MWh)": fin["lcos"] if fin["lcos"] != float("inf") else None,
                "NPV (€)": fin["npv"],
                "AC (€/yr)": fin["ac"],
                "IRR (%)": fin["irr"] * 100.0 if fin["irr"] is not None else None,
            })
    return pd.DataFrame(rows)


def _build_lcos_sensitivity_chart(df: pd.DataFrame) -> dict:
    """Grouped bar chart: LCOS vs. variation for each parameter."""
    params_list = df["Parameter"].unique().tolist()
    variations = df["Variation"].unique().tolist()

    series = []
    colors = ["#e15759", "#f28e2c", "#4e79a7", "#59a14f", "#76b7b2"]
    for i, var in enumerate(variations):
        data = []
        for param in params_list:
            subset = df[(df["Parameter"] == param) & (df["Variation"] == var)]
            if len(subset) > 0:
                v = subset["LCOS (€/MWh)"].iloc[0]
                if v is not None and np.isfinite(float(v)):
                    data.append(round(float(v), 2))
                else:
                    data.append(None)
            else:
                data.append(None)
        series.append({
            "name": var,
            "type": "bar",
            "data": data,
            "itemStyle": {"color": colors[i % len(colors)]},
        })

    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": params_list, "name": "Parameter", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "axisLabel": {"fontSize": 12}},
        "yAxis": {"name": "LCOS (€/MWh)", "type": "value", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "toolbox": {"feature": {"restore": {}}},
        "series": series,
    }


def _build_lifetime_cashflow_chart(params: DispatchParams, fin: dict) -> dict:
    """Stacked bars per year: revenue / costs + cumulative NPV line."""
    T = int(params.project_lifetime_years)
    r = fin["r"]
    retentions = _calendar_fade_series(params)
    years = list(range(1, T + 1))

    revenue_yr = [fin["annual_revenue"] * retentions[y - 1] for y in years]
    opex_yr = [fin["annual_opex"]] * T
    wear_yr = [fin["annual_wear_cost"] * retentions[y - 1] for y in years]
    cal_yr = [fin["annual_calendar_cost"] * retentions[y - 1] for y in years]
    net_yr = [revenue_yr[i] - opex_yr[i] - wear_yr[i] - cal_yr[i] for i in range(T)]

    cum_npv = []
    running = -fin["capex"]
    for i, cash in enumerate(net_yr):
        if r == 0.0:
            running += cash
        else:
            running += cash / ((1.0 + r) ** (i + 1))
        cum_npv.append(round(running, 0))

    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": [str(y) for y in years], "name": "Year", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "axisLabel": {"fontSize": 12}},
        "yAxis": [
            {"name": "Annual cash flow (€)", "type": "value", "position": "left", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
            {"name": "Cumulative NPV (€)", "type": "value", "position": "right", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": False}},
        ],
        "toolbox": {"feature": {"restore": {}}},
        "dataZoom": [
            {"type": "slider", "show": True, "textStyle": {"color": "#666"}, "fillerColor": "rgba(167, 183, 204, 0.1)", "height": 22}
        ],
        "series": [
            {
                "name": "Revenue",
                "type": "bar",
                "stack": "cash",
                "data": [round(v, 0) for v in revenue_yr],
                "itemStyle": {"color": "#59a14f"},
            },
            {
                "name": "OPEX",
                "type": "bar",
                "stack": "cash",
                "data": [round(-v, 0) for v in opex_yr],
                "itemStyle": {"color": "#e15759"},
            },
            {
                "name": "Wear cost",
                "type": "bar",
                "stack": "cash",
                "data": [round(-v, 0) for v in wear_yr],
                "itemStyle": {"color": "#f28e2c"},
            },
            {
                "name": "Calendar cost",
                "type": "bar",
                "stack": "cash",
                "data": [round(-v, 0) for v in cal_yr],
                "itemStyle": {"color": "#b07aa1"},
            },
            {
                "name": "Cumulative NPV",
                "type": "line",
                "yAxisIndex": 1,
                "data": cum_npv,
                "itemStyle": {"color": "#4e79a7"},
                "lineStyle": {"width": 2},
                "showSymbol": False,
                "areaStyle": {"opacity": 0.1, "color": "#4e79a7"},
            },
        ],
    }


def _build_cost_structure_chart(fin: dict) -> dict:
    """Donut chart of annualized cost components."""
    components = [
        ("CAPEX amortisation", fin["capex"] * fin["crf"]),
        ("Fixed OPEX", fin["annual_opex"]),
        ("Wear cost", fin["annual_wear_cost"]),
        ("Calendar cost", fin["annual_calendar_cost"]),
    ]
    data = [{"name": name, "value": round(max(v, 0), 0)} for name, v in components]
    return {
        "tooltip": {"trigger": "item", "textStyle": {"fontSize": 13}, "formatter": "{b}: {c} € ({d}%)"},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "series": [
            {
                "name": "Cost structure",
                "type": "pie",
                "radius": ["40%", "70%"],
                "avoidLabelOverlap": False,
                "itemStyle": {"borderRadius": 6, "borderColor": "#fff", "borderWidth": 2},
                "label": {"show": True, "formatter": "{b}\n{d}%"},
                "emphasis": {"label": {"show": True, "fontSize": 14, "fontWeight": "bold"}},
                "data": data,
            }
        ],
    }


def _build_npv_sensitivity_chart(df: pd.DataFrame) -> dict:
    """Grouped bar chart: NPV vs. variation for each parameter."""
    params_list = df["Parameter"].unique().tolist()
    variations = df["Variation"].unique().tolist()

    series = []
    colors = ["#e15759", "#f28e2c", "#4e79a7", "#59a14f", "#76b7b2"]
    for i, var in enumerate(variations):
        data = []
        for param in params_list:
            subset = df[(df["Parameter"] == param) & (df["Variation"] == var)]
            if len(subset) > 0:
                v = subset["NPV (€)"].iloc[0]
                if v is not None and np.isfinite(float(v)):
                    data.append(round(float(v), 0))
                else:
                    data.append(None)
            else:
                data.append(None)
        series.append({
            "name": var,
            "type": "bar",
            "data": data,
            "itemStyle": {"color": colors[i % len(colors)]},
        })

    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "textStyle": {"fontSize": 13}},
        "legend": {"top": "top", "textStyle": {"fontSize": 12}},
        "grid": {"left": "3%", "right": "4%", "bottom": "15%", "top": "12%", "containLabel": True},
        "xAxis": {"type": "category", "data": params_list, "name": "Parameter", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "axisLabel": {"fontSize": 12}},
        "yAxis": {"name": "NPV (€)", "type": "value", "nameTextStyle": {"fontSize": 13, "fontWeight": "bold"}, "splitLine": {"show": True, "lineStyle": {"type": "dashed", "opacity": 0.3}}},
        "toolbox": {"feature": {"restore": {}}},
        "series": series,
    }




def _style_schedule(df: pd.DataFrame):
    """Return a colour-coded Styler for the hour-by-hour table."""
    renamed = df.copy()
    renamed.columns = [
        "Time",
        "Price (€/MWh)",
        "Generation (MWh)",
        "Charge (MWh)",
        "Discharge (MWh)",
        "Curtailed (MWh)",
        "SoC (MWh)",
        "Net export (MWh)",
        "Revenue (€)",
    ]

    def _red(val):
        if pd.isna(val) or val == 0:
            return ""
        return "background-color: #ffe6e6; color: #cc0000;"

    def _green(val):
        if pd.isna(val) or val == 0:
            return ""
        return "background-color: #e6ffe6; color: #006600;"

    def _yellow(val):
        if pd.isna(val) or val == 0:
            return ""
        return "background-color: #fff8e6; color: #cc8800;"

    def _blue(val):
        if pd.isna(val):
            return ""
        return "background-color: #e6f0ff; color: #0044cc;"

    def _pos_neg(val):
        if pd.isna(val) or val == 0:
            return ""
        if val > 0:
            return "background-color: #e6ffe6; color: #006600;"
        return "background-color: #ffe6e6; color: #cc0000;"

    return (
        renamed.style
        .map(_red, subset=["Charge (MWh)"])
        .map(_green, subset=["Discharge (MWh)"])
        .map(_yellow, subset=["Curtailed (MWh)"])
        .map(_blue, subset=["SoC (MWh)"])
        .map(_pos_neg, subset=["Net export (MWh)", "Revenue (€)"])
        .format(
            {
                "Time": "{:%Y-%m-%d %H:%M}",
                "Price (€/MWh)": "{:.2f}",
                "Generation (MWh)": "{:.2f}",
                "Charge (MWh)": "{:.2f}",
                "Discharge (MWh)": "{:.2f}",
                "Curtailed (MWh)": "{:.2f}",
                "SoC (MWh)": "{:.2f}",
                "Net export (MWh)": "{:.2f}",
                "Revenue (€)": "{:.2f}",
            }
        )
    )

def render_results(df_merged: pd.DataFrame, params: DispatchParams, run_clicked: bool) -> None:
    """Run the solver (when triggered) and render the results panel."""
    st.subheader("🔋 Battery Dispatch Optimization")

    if df_merged is None or df_merged.empty:
        st.info("Load generation and price data to run the optimizer.")
        return
    if df_merged["Price"].isna().all():
        st.info(
            "No market clearing prices available for this period. "
            "Sync prices from the sidebar first."
        )
        return

    if run_clicked:
        with st.status(
            f"Solving {params.algorithm} ({params.horizon_mode})…", expanded=False
        ) as status:
            try:
                result = optimize(df_merged, params)
            except Exception as exc:
                status.update(label=f"❌ Solver error: {exc}", state="error")
                st.exception(exc)
                return
            status.update(
                label=(
                    f"✅ Solved {result.windows_solved} window(s) "
                    f"in {result.solve_seconds:.2f}s"
                ),
                state="complete",
            )
        st.session_state[_RUN_KEY] = result
        st.session_state[_RUN_PARAMS_KEY] = params

    result: DispatchResult | None = st.session_state.get(_RUN_KEY)
    if result is None:
        st.caption(
            "Configure the battery in the sidebar and click "
            "**▶ Run optimization** to compute the dispatch schedule."
        )
        return

    last_params: DispatchParams | None = st.session_state.get(_RUN_PARAMS_KEY)
    if last_params is not None and last_params != params:
        st.caption(
            "⚠ Sidebar parameters differ from the last run. "
            "Click **▶ Run optimization** to refresh."
        )

    st.caption(
        f"Algorithm: **{result.solver_status}** · "
        f"{result.windows_solved} window(s) solved · "
        f"{result.windows_failed} failed"
    )

    # --- compute cycle KPIs ---
    if result.schedule.empty:
        efc = 0.0
        charge_h = 0
        discharge_h = 0
    else:
        total_discharge_mwh = float(result.schedule["discharge"].sum())
        capacity_mwh = max(
            float(last_params.capacity_mwh)
            if last_params is not None
            else float(params.capacity_mwh),
            1.0,
        )
        efc = total_discharge_mwh / capacity_mwh
        charge_h = int((result.schedule["charge"] > 1e-9).sum())
        discharge_h = int((result.schedule["discharge"] > 1e-9).sum())

    # KPIs — row 1
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baseline revenue", _format_eur(result.baseline_revenue))
    k2.metric("Optimized revenue", _format_eur(result.optimized_revenue))
    k3.metric("Uplift", _format_eur(result.uplift))
    k4.metric(
        "Uplift %",
        f"{result.uplift_pct:+.2f}%",
        # delta=f"{result.uplift_pct:+.2f}%" if result.baseline_revenue else None,
    )

    # KPIs — row 2
    c1, c2, c3, _ = st.columns(4)
    c1.metric("Equivalent full cycles", f"{efc:.1f}")
    c2.metric("Charge hours", f"{charge_h} h")
    c3.metric("Discharge hours", f"{discharge_h} h")

    # KPIs — row 3 (degradation)
    total_discharge = float(result.schedule["discharge"].sum()) if not result.schedule.empty else 0.0
    wear_total = total_discharge * params.wear_cost_eur_per_mwh
    blended_deg = params.degradation_cost_per_mwh
    _reten = _calendar_fade_series(params)
    avg_retention_pct = sum(_reten) / len(_reten) * 100.0 if _reten else 100.0
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total wear cost", _format_eur(wear_total))
    d2.metric("Blended deg. cost/MWh", f"{blended_deg:.2f} €/MWh")
    d3.metric("Avg retention", f"{avg_retention_pct:.1f}%")
    d4.metric(
        "EOL capacity",
        f"{params.capacity_mwh * params.eol_retention_pct / 100:.1f} MWh"
    )


    for note in result.notes:
        st.caption(f"• {note}")

    # --- Financial Metrics ---
    st.subheader("💰 Financial Metrics")
    fin = _calc_financials(result, params)

    fm1, fm2, fm3, fm4 = st.columns(4)
    fm1.metric("CAPEX", _format_eur(fin["capex"]))
    fm2.metric("NPV", _format_eur(fin["npv"]))
    fm3.metric("IRR", f"{fin['irr']*100:.1f}%" if fin["irr"] is not None else "N/A")
    fm4.metric(
        "Payback",
        f"{fin['payback']:.1f} yr" if fin["payback"] != float("inf") else "∞"
    )

    fm5, fm6, fm7, _ = st.columns(4)
    fm5.metric("Annualized Cost", _format_eur(fin["ac"]))
    fm6.metric(
        "LCOS",
        f"{fin['lcos']:,.2f} €/MWh" if fin["lcos"] != float("inf") else "N/A"
    )
    fm7.metric("Annual net cash flow", _format_eur(fin["annual_net_cash_flow"]))

    # KPIs — row 3 (lifetime totals)
    lifetime_revenue = fin["annual_revenue"] * fin["T"] * fin["avg_retention"]
    lifetime_cost = fin["capex"] + fin["annual_opex"] * fin["T"] + fin["annual_wear_cost"] * fin["T"] * fin["avg_retention"] + fin["annual_calendar_cost"] * fin["T"] * fin["avg_retention"]
    lifetime_net = lifetime_revenue - lifetime_cost + fin["capex"]  # add back CAPEX since it's in lifetime_cost
    roi_pct = (lifetime_net / fin["capex"] * 100.0) if fin["capex"] > 0 else 0.0
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Lifetime revenue", _format_eur(lifetime_revenue))
    t2.metric("Lifetime cost", _format_eur(lifetime_cost))
    t3.metric("Lifetime net profit", _format_eur(lifetime_net))
    t4.metric("ROI", f"{roi_pct:.0f}%" if fin["capex"] > 0 else "N/A")

    st.caption(
        f"Based on {fin['n_days']:.1f} day(s) of dispatch data, "
        f"annualised to {fin['T']} years at {params.interest_rate_pct:.1f}% discount."
    )

    # --- Cost Structure ---
    st.subheader("💰 Cost Structure")
    st.caption(
        "How the Annualized Cost is composed: CAPEX amortisation, fixed OPEX, "
        "wear cost and calendar fade cost."
    )
    c1, c2 = st.columns([3, 2])
    with c1:
        st_echarts(_build_cost_structure_chart(fin), height="340px")
    with c2:
        st.metric("CAPEX amortisation / yr", _format_eur(fin["capex"] * fin["crf"]))
        st.metric("Fixed OPEX / yr", _format_eur(fin["annual_opex"]))
        st.metric("Wear cost / yr", _format_eur(fin["annual_wear_cost"]))
        st.metric("Calendar cost / yr", _format_eur(fin["annual_calendar_cost"]))
        st.metric("CRF", f"{fin['crf']:.4f}")
        # st.metric("Avg retention", f"{fin['avg_retention']*100:.1f}%")

    st.subheader("🔋 Calendar Fade — Capacity Retention over Project Life")
    st.caption(
        f"Year-1 fade {params.year1_fade_pct:.1f}%, long-term fade {params.long_term_fade_pct_per_yr:.1f}%/yr, "
        f"EOL floor {params.eol_retention_pct:.0f}%."
    )
    st_echarts(_build_calendar_fade_chart(params), height="340px")

    st.subheader("📈 Project Lifetime Cash Flow")
    st.caption(
        "Year-by-year revenue, costs and net cash flow. "
        "The cumulative NPV line (right axis) shows when the project breaks even."
    )
    st_echarts(_build_lifetime_cashflow_chart(params, fin), height="420px")

    st.subheader("🔬 LCOS Sensitivity Analysis")
    st.caption(
        "LCOS, NPV and IRR when unit CAPEX, fixed OPEX or interest rate "
        "are varied ±20% around the base case."
    )
    sens_df = _lcos_sensitivity(result, params)
    tab_lcos, tab_npv = st.tabs(["LCOS Sensitivity", "NPV Sensitivity"])
    with tab_lcos:
        st_echarts(_build_lcos_sensitivity_chart(sens_df), height="380px")
    with tab_npv:
        st_echarts(_build_npv_sensitivity_chart(sens_df), height="380px")
    st.dataframe(
        sens_df,
        hide_index=True,
        column_config={
            "Parameter": st.column_config.TextColumn("Parameter"),
            "Variation": st.column_config.TextColumn("Variation"),
            "Value": st.column_config.NumberColumn("Value", format="%.2f"),
            "LCOS (€/MWh)": st.column_config.NumberColumn("LCOS (€/MWh)", format="%.2f"),
            "NPV (€)": st.column_config.NumberColumn("NPV (€)", format="%.0f"),
            "AC (€/yr)": st.column_config.NumberColumn("AC (€/yr)", format="%.0f"),
            "IRR (%)": st.column_config.NumberColumn("IRR (%)", format="%.1f"),
        },
    )

    if result.schedule.empty:
        return

    st.subheader("📊 Revenue at dispatch — daily breakdown")
    st_echarts(
        _build_daily_revenue_chart(result.schedule), height="380px"
    )

    st.subheader("🔋 Daily Degradation Cost (Wear)")
    st.caption(
        f"Wear cost = discharge MWh × {params.wear_cost_eur_per_mwh:.1f} €/MWh. "
        "Calendar fade is amortised across the project lifetime."
    )
    st_echarts(
        _build_daily_degradation_chart(result.schedule, params), height="340px"
    )

    st.subheader("📈 Uplift gained by the battery")
    st_echarts(
        _build_cumulative_uplift_chart(result.schedule), height="380px"
    )

    st.subheader("⚡ Battery behaviour, hour by hour")
    # st_echarts(
    #     _build_battery_behaviour_chart(result.schedule), height="380px"
    # )

    # st.subheader("� Battery action vs. spot price")
    st.caption("Green bars (discharge) cluster around price peaks — red bars (charge) drop into price troughs.")
    st_echarts(
        _build_battery_action_vs_price_chart(result.schedule), height="380px"
    )

    st.subheader("�🕒 Charging / discharging frequency")
    st.caption("Average MWh charged and discharged at each hour of the day.")
    st_echarts(
        _build_hour_of_day_chart(result.schedule), height="380px"
    )

    st.subheader("📈 Price · SoC · Net export")
    st_echarts(_build_chart(result.schedule), height="720px")

    st.subheader("📉 Price distribution")
    st.caption("How often the optimizer sits idle, charges, or discharges — and at what price levels.")
    st_echarts(
        _build_price_distribution_chart(result.schedule), height="340px"
    )

    st.subheader("🔬 How does revenue and project value scale with battery size?")
    st.caption(
        "Re-solves the dispatch with LP across a range of battery "
        "capacities (charge / discharge power kept proportional to capacity). "
        "NPV and LCOS are computed using the Cost & Financing parameters."
    )
    sweep_clicked = st.button(
        "▶ Run sensitivity sweep",
        help="Solve ~10 capacity points around the configured value.",
        key="sensitivity_sweep_button",
        width='stretch',
    )
    if sweep_clicked:
        with st.status("Running sensitivity sweep…", expanded=False) as status:
            try:
                sweep_df = _run_capacity_sweep(df_merged, params)
            except Exception as exc:
                status.update(label=f"❌ Sweep failed: {exc}", state="error")
                sweep_df = None
            else:
                status.update(
                    label=f"✅ {len(sweep_df)} point(s) solved",
                    state="complete",
                )
        if sweep_df is not None and not sweep_df.empty:
            st.session_state[_SWEEP_KEY] = sweep_df
            st.session_state[_SWEEP_FOR_PARAMS_KEY] = params
    sweep_df = st.session_state.get(_SWEEP_KEY)
    sweep_for = st.session_state.get(_SWEEP_FOR_PARAMS_KEY)
    if sweep_for is not None and sweep_for != params:
        st.caption(
            "⚠ Sidebar parameters differ from the last sweep. "
            "Click **▶ Run sensitivity sweep** to refresh."
        )
    if sweep_df is not None and not sweep_df.empty:
        st_echarts(_build_sensitivity_chart(sweep_df), height="380px")
        st.dataframe(
            sweep_df,
            width='stretch',
            hide_index=True,
            column_config={
                "capacity_mwh": st.column_config.NumberColumn(
                    "Capacity (MWh)", format="%.1f"
                ),
                "baseline_revenue": st.column_config.NumberColumn(
                    "Baseline (€)", format="%.0f"
                ),
                "optimized_revenue": st.column_config.NumberColumn(
                    "Optimized (€)", format="%.0f"
                ),
                "uplift": st.column_config.NumberColumn(
                    "Uplift (€)", format="%.0f"
                ),
                "npv": st.column_config.NumberColumn(
                    "NPV (€)", format="%.0f"
                ),
                "lcos": st.column_config.NumberColumn(
                    "LCOS (€/MWh)", format="%.2f"
                ),
            },
        )

    st.subheader("📋 Hour-by-hour operations table")
    display_cols = [
        "timestamp", "price", "generation", "charge", "discharge",
        "curtailed", "soc", "net_export", "revenue",
    ]
    st.dataframe(
        _style_schedule(result.schedule[display_cols]),
        width="stretch",
        hide_index=True,
    )

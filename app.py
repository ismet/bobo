"""Streamlit UI for browsing EPIAS power-plant data backed by a local DuckDB.

Sync logic and storage live in ``db.py``; HTTP retry/chunking lives in
``data_fetch.py``. This module wires them into Streamlit widgets and renders
the generation-vs-price chart.
"""

import faulthandler
faulthandler.enable()

import os
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import db
from callbacks import notify_early_exit, notify_rate_limit
from charts import render_generation_price_chart
from config import FUEL_MAP, RESPONSIVE_CSS
from data_loaders import load_mcp_from_db, load_pp_list_from_db, load_rt_gen_from_db
from dispatch_ui import render_results as render_dispatch_results
from dispatch_ui import render_sidebar as render_dispatch_sidebar
from sync_ui import mcp_summary, pp_summary, rt_gen_summary, run_sync

# Load environment variables explicitly (eptr2 also reads them, but this
# validates early so we can show a helpful message instead of a stack trace).
load_dotenv()

# Validate required environment variables
required_env_vars = ["EPTR_USERNAME", "EPTR_PASSWORD"]
missing = [var for var in required_env_vars if not os.getenv(var)]
if missing:
    st.error(f"Missing required environment variables: {', '.join(missing)}. "
             "Please set them in your .env file (local) or Streamlit secrets (cloud).")
    st.stop()

st.set_page_config(page_title="EPIAS Power Plant Explorer", layout="wide")
st.title("⚡ EPIAS Power Plant Battery Storage Optimizer")

st.markdown(RESPONSIVE_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# Authentication guard
# ------------------------------------------------------------------
username = os.getenv("EPTR_USERNAME")
password = os.getenv("EPTR_PASSWORD")

if not username or not password:
    st.error(
        "Missing EPIAS credentials. Please set `EPTR_USERNAME` and `EPTR_PASSWORD` in your `.env` file."
    )
    st.stop()

# st.sidebar.success("Credentials loaded from `.env`")

# ------------------------------------------------------------------
# Initialize session state for tracking initial syncs
# ------------------------------------------------------------------
if "initial_syncs_completed" not in st.session_state:
    st.session_state.initial_syncs_completed = False

# ------------------------------------------------------------------
# Run initial syncs on first app load
# ------------------------------------------------------------------
if not st.session_state.initial_syncs_completed:
    with st.expander("🔄 Running initial syncs...", expanded=True):
        try:
            run_sync(
                "Syncing power plant list to DuckDB…",
                lambda cb: db.sync_pp_list(
                    FUEL_MAP, progress_cb=cb, on_rate_limit=notify_rate_limit
                ),
                pp_summary,
            )
            load_pp_list_from_db.clear()

            run_sync(
                "Syncing market clearing prices to DuckDB…",
                lambda cb: db.sync_mcp(
                    progress_cb=cb,
                    on_rate_limit=notify_rate_limit,
                    on_early_exit=notify_early_exit,
                ),
                mcp_summary,
            )
            load_mcp_from_db.clear()

            st.success("✅ Initial syncs completed!")
            st.session_state.initial_syncs_completed = True
        except Exception as e:
            st.error(f"Failed to run initial syncs: {e}")

# ------------------------------------------------------------------
# Local DuckDB sync (hidden Database section in sidebar)
# ------------------------------------------------------------------
# with st.sidebar.expander("🗄️ Database", expanded=False):
#     col1, col2 = st.sidebar.columns(2)
#     with col1:
#         sync_clicked = st.button(
#             "🔄 Sync Plants",
#             help=f"Fetch latest pp-list from EPIAS into {db.DB_PATH.name} (table \"{db.PP_LIST_TABLE}\").",
#         )
#     with col2:
#         sync_mcp_clicked = st.button(
#             "💰 Sync Prices",
#             help=f"Fetch market clearing prices from EPIAS into {db.DB_PATH.name} (table \"{db.MCP_TABLE}\").",
#         )

#     if sync_clicked:
#         run_sync(
#             "Syncing power plant list to DuckDB…",
#             lambda cb: db.sync_pp_list(
#                 FUEL_MAP, progress_cb=cb, on_rate_limit=notify_rate_limit
#             ),
#             pp_summary,
#         )
#         load_pp_list_from_db.clear()

#     if sync_mcp_clicked:
#         run_sync(
#             "Syncing market clearing prices to DuckDB…",
#             lambda cb: db.sync_mcp(
#                 progress_cb=cb,
#                 on_rate_limit=notify_rate_limit,
#                 on_early_exit=notify_early_exit,
#             ),
#             mcp_summary,
#         )
#         load_mcp_from_db.clear()

# ------------------------------------------------------------------
# Load data from local DuckDB pp-list
# ------------------------------------------------------------------
df_pp = load_pp_list_from_db()
if df_pp.empty:
    st.warning(
        "Local power plant list is empty. Click **🔄 Sync Power Plant List** "
        "in the sidebar to populate it from EPIAS."
    )
    st.stop()

# ------------------------------------------------------------------
# Sidebar selection (cascading, sourced from "pp-list" table)
# ------------------------------------------------------------------
st.sidebar.subheader("🔍 Plant Selection")

resource_types = sorted(
    r for r in df_pp["resourceType"].dropna().unique().tolist() if r
)
if not resource_types:
    st.error("No resource types found in the local pp-list table.")
    st.stop()

default_type_index = resource_types.index("Wind") if "Wind" in resource_types else 0

selected_type = st.sidebar.selectbox(
    "Resource Type",
    options=resource_types,
    index=default_type_index,
    placeholder="Choose a resource type…",
)

if selected_type is None:
    plant_id_options: list[int] = []
    plant_label_map: dict[int, str] = {}
    plant_disabled = True
    plant_placeholder = "Select a resource type first"
    plant_index = None
else:
    filtered = pd.DataFrame(df_pp[df_pp["resourceType"] == selected_type])
    plants_for_type = filtered.sort_values(by="shortName")
    plant_id_options = plants_for_type["id"].astype(int).tolist()
    plant_label_map = dict(
        zip(
            plants_for_type["id"].astype(int).tolist(),
            plants_for_type["shortName"]
            .fillna(plants_for_type["name"])
            .astype(str)
            .tolist(),
        )
    )
    plant_disabled = False
    plant_placeholder = "Choose a power plant…"
    # Default to Karadere RES if available in this resource type
    karadere_id = next(
        (k for k, v in plant_label_map.items() if v == "Karadere RES"),
        None,
    )
    plant_index = (
        plant_id_options.index(karadere_id)
        if karadere_id is not None and karadere_id in plant_id_options
        else 0
    )

selected_pp_id = st.sidebar.selectbox(
    "Power Plant",
    options=plant_id_options,
    index=plant_index,
    format_func=lambda i: plant_label_map.get(int(i), str(i)),
    placeholder=plant_placeholder,
    disabled=plant_disabled,
)

# ------------------------------------------------------------------
# Date range
# ------------------------------------------------------------------
today = datetime.now().date()
max_selectable = today - timedelta(days=1)
default_end = max_selectable
default_start = default_end - timedelta(days=365)
date_range = st.sidebar.date_input(
    "📅 Date Range",
    value=(default_start, default_end),
    max_value=max_selectable,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    st.info("Please select both a start and an end date to load generation data.")
    st.stop()

if start_date >= today or end_date >= today:
    st.warning("Date range must be strictly before today.")
    st.stop()

if start_date > end_date:
    st.warning("Start date must be on or before the end date.")
    st.stop()

# ------------------------------------------------------------------
# Auto-sync rt-gen for the selected plant, then render from local DB
# ------------------------------------------------------------------
if selected_type is None or selected_pp_id is None:
    st.info("Select a resource type and a power plant to load generation data.")
    st.stop()

selected_pp_id = int(selected_pp_id)
selected_label = plant_label_map.get(selected_pp_id, str(selected_pp_id))
selected_plant_row = df_pp[df_pp["id"] == selected_pp_id].iloc[0]
selected_eic = selected_plant_row.get("eic")
if pd.isna(selected_eic) or selected_eic in (None, ""):
    selected_eic = "N/A"

# Sync once per (plant, end_date) within the session; the underlying sync is
# incremental so re-running it is cheap, but skipping avoids re-rendering the
# status panel on every Streamlit rerun.
sync_key = (selected_pp_id, end_date.isoformat())
if st.session_state.get("rt_gen_synced_for") != sync_key:
    with st.status(
        f"Syncing rt-gen for {selected_label}…", expanded=False
    ) as status:
        progress_bar = st.progress(0.0, text="Starting…")

        def _on_plant_progress(fraction: float, message: str) -> None:
            progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)

        try:
            stats = db.sync_rt_gen_for_plant(
                selected_pp_id,
                progress_cb=_on_plant_progress,
                on_rate_limit=notify_rate_limit,
                on_early_exit=notify_early_exit,
            )
        except Exception as exc:
            status.update(label=f"❌ rt-gen sync failed: {exc}", state="error")
            st.stop()
        else:
            progress_bar.progress(1.0, text="Done")
            status.update(label=rt_gen_summary(stats), state="complete")
    st.session_state["rt_gen_synced_for"] = sync_key
    load_rt_gen_from_db.clear()

# Query max generation from all historical rt-gen data for battery defaults
max_gen = db.get_max_generation_for_plant(selected_pp_id)

# Reset battery widget defaults when plant changes or max generation changes
last_battery_plant = st.session_state.get("last_battery_plant_id")
last_max_key = f"max_gen_{selected_pp_id}"
last_max = st.session_state.get(last_max_key)

default_power = max_gen if max_gen is not None else 10.0

default_capacity = default_power * 2.0

if last_battery_plant != selected_pp_id or last_max != max_gen:
    st.session_state["power_charge"] = default_power
    st.session_state["power_discharge"] = default_power
    st.session_state["capacity"] = default_capacity
    st.session_state["export_cap"] = default_power
    st.session_state["last_battery_plant_id"] = selected_pp_id
    st.session_state[last_max_key] = max_gen

# ------------------------------------------------------------------
# Battery dispatch optimization sidebar (params + run trigger)
# ------------------------------------------------------------------
dispatch_params, dispatch_run = render_dispatch_sidebar(default_power=default_power)

st.subheader(selected_label)
st.caption(
    f"Plant ID: {selected_pp_id} · EIC: {selected_eic} · "
    f"Resource Type: {selected_type} · "
    f"Period: {start_date.isoformat()} → {end_date.isoformat()}"
)

df_rt_db = load_rt_gen_from_db(selected_pp_id, start_date, end_date)
df_mcp_db = load_mcp_from_db(start_date, end_date)

if df_rt_db.empty:
    st.info(
        "No real-time generation data available for the selected plant and "
        "period in the local database."
    )
else:
    if not df_mcp_db.empty:
        df_merged = df_rt_db[["date", "total"]].merge(
            df_mcp_db[["date", "price"]], on="date", how="left"
        )
    else:
        df_merged = df_rt_db[["date", "total"]].copy()
        df_merged["price"] = pd.NA
    df_merged["date"] = pd.to_datetime(df_merged["date"])
    df_merged["total"] = pd.to_numeric(df_merged["total"], errors="coerce")
    df_merged["price"] = pd.to_numeric(df_merged["price"], errors="coerce")
    df_merged = df_merged.rename(
        columns={"date": "Date", "total": "Generation", "price": "Price"}
    )

    render_generation_price_chart(df_merged, start_date, end_date)

    render_dispatch_results(df_merged, dispatch_params, dispatch_run)

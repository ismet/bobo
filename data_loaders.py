"""Streamlit-cached wrappers around db read paths."""

import pandas as pd
import streamlit as st

import db


@st.cache_data(ttl=60, show_spinner="Loading power plants from local database...")
def load_pp_list_from_db() -> pd.DataFrame:
    return db.load_pp_list()


@st.cache_data(ttl=60, show_spinner="Loading generation from local database...")
def load_rt_gen_from_db(pp_id: int, start_date, end_date) -> pd.DataFrame:
    return db.load_rt_gen(pp_id, start_date, end_date)


@st.cache_data(ttl=60, show_spinner="Loading market prices from local database...")
def load_mcp_from_db(start_date, end_date) -> pd.DataFrame:
    return db.load_mcp(start_date, end_date)

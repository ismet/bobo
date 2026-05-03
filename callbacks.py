"""Streamlit-aware notification callbacks used by sync operations."""

import streamlit as st

from data_fetch import RT_GEN_MAX_DAYS


def notify_rate_limit(delay: float, attempt: int) -> None:
    """Display a toast when the EPIAS rate limit is hit."""
    try:
        st.toast(
            f"EPIAS rate limit hit; retrying in {delay:.0f}s (attempt {attempt})…",
            icon="⏳",
        )
    except Exception:
        pass


def notify_early_exit(empty_chunks: int) -> None:
    """Display a toast when sync stops early due to empty chunks."""
    try:
        approx_days = empty_chunks * RT_GEN_MAX_DAYS
        st.toast(
            f"No data in the first {empty_chunks} chunks (~{approx_days} days); "
            "stopping early to conserve API quota.",
            icon="⚠️",
        )
    except Exception:
        pass

"""Streamlit UI helpers for running db.sync_* functions inside a status panel."""

from typing import Callable, Optional

import streamlit as st

ProgressCallback = Callable[[float, str], None]


def run_sync(
    label: str,
    sync_fn: Callable[[Optional[ProgressCallback]], dict],
    summary_fn: Callable[[dict], str],
) -> None:
    """Run a ``db.sync_*`` function inside a Streamlit ``st.status`` panel."""
    with st.status(label, expanded=True) as status:
        progress_bar = st.progress(0.0, text="Starting…")

        def _on_progress(fraction: float, message: str) -> None:
            progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)
            st.write(f"• {message}")

        try:
            stats = sync_fn(_on_progress)
        except Exception as exc:
            status.update(label=f"❌ {label} failed: {exc}", state="error")
            return

        progress_bar.progress(1.0, text="Done")
        status.update(label=summary_fn(stats), state="complete")


def pp_summary(stats: dict) -> str:
    """Format a human-readable summary for power-plant-list sync stats."""
    return (
        f"✅ Synced {stats['fetched']} plants — "
        f"{stats['inserted']} new, "
        f"{stats['updated']} updated, "
        f"{stats['deleted']} deleted, "
        f"{stats['unchanged']} unchanged. "
        f"Total in DB: {stats['total_in_db']}"
    )


def mcp_summary(stats: dict) -> str:
    """Format a human-readable summary for market-clearing-price sync stats."""
    return (
        f"✅ Synced {stats['fetched']} prices — "
        f"{stats['inserted']} new, "
        f"{stats['unchanged']} unchanged. "
        f"Total in DB: {stats['total_in_db']}"
    )


def rt_gen_summary(stats: dict) -> str:
    """Format a human-readable summary for real-time-generation sync stats."""
    return (
        f"✅ Synced {stats['fetched']} rows — "
        f"{stats['inserted']} new, "
        f"{stats['unchanged']} unchanged. "
        f"Plant total in DB: {stats['total_in_db']}"
    )

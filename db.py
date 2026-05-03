"""Local DuckDB storage layer for EPIAS data.

Encapsulates the schema, sync, and read paths for three tables:

* ``pp-list``  — registered power plants (UEVCB).
* ``mcp``      — day-ahead market clearing prices.
* ``rt-gen``   — per-plant real-time generation.

All sync functions accept an optional ``progress_cb(fraction, message)`` so
callers can drive a UI progress bar without coupling to Streamlit here.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import duckdb
import pandas as pd
from eptr2 import EPTR2

from data_fetch import (
    RT_GEN_MAX_DAYS,
    EarlyExitCallback,
    RateLimitCallback,
    call_with_retry,
    chunked_call,
)

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "epias_data.db"


def get_duckdb_connection_string() -> str:
    """Return DuckDB connection string.

    Priority:
    1. MOTHERDUCK_URL env var (Cloud deployment)
    2. Local file path (development)
    """
    md_url = os.environ.get("MOTHERDUCK_URL")
    if md_url:
        return md_url
    return str(DB_PATH)


_con_lazy: Optional[duckdb.DuckDBPyConnection] = None


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection (cached for reuse).
    
    Note: The cache ignores read_only after first connection is created.
    """
    global _con_lazy
    if _con_lazy is None:
        _con_lazy = duckdb.connect(get_duckdb_connection_string(), read_only=False)
    return _con_lazy

PP_LIST_TABLE = "pp-list"
MCP_TABLE = "mcp"
RT_GEN_TABLE = "rt-gen"

# Day-ahead market started in late 2009 but earlier dates return no data; the
# observed historical edge for both mcp and rt-gen is 2011-12-01.
DEFAULT_HISTORY_START = date(2011, 12, 1)

MCP_CHUNK_DAYS = 360

# Resource columns reported by the rt-gen endpoint, in the order they are
# persisted to the local table. For per-plant calls only the columns matching
# the plant's fuel type carry non-zero values; the rest are zero.
RT_GEN_VALUE_COLS: tuple[str, ...] = (
    "total",
    "naturalGas",
    "dammedHydro",
    "lignite",
    "river",
    "importCoal",
    "wind",
    "sun",
    "fueloil",
    "geothermal",
    "asphaltiteCoal",
    "blackCoal",
    "biomass",
    "naphta",
    "lng",
    "importExport",
    "wasteheat",
)

ProgressCallback = Callable[[float, str], None]
SyncStats = dict[str, int]


def _step(progress_cb: Optional[ProgressCallback], fraction: float, message: str) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(fraction, message)
    except Exception:
        logger.debug("progress callback raised; ignoring", exc_info=True)


@contextmanager
def connect(read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a DuckDB connection (cached for reuse)."""
    con = get_connection(read_only=read_only)
    try:
        yield con
    finally:
        pass  # Keep connection open for reuse


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = ?",
        [name],
    ).fetchone()
    return row is not None


def _yesterday() -> date:
    return datetime.now().date() - timedelta(days=1)


def _normalize_timestamp_column(series: pd.Series) -> pd.Series:
    """Return ``series`` parsed as Istanbul-local naive timestamps.

    Endpoint values are tz-aware ISO timestamps spanning DST transitions
    (Turkey observed DST until 2016) so offsets are mixed. Normalise via UTC,
    convert to Istanbul local time, then strip the tz to store a naive local
    TIMESTAMP, matching the table column type.
    """
    return (
        pd.to_datetime(series, errors="coerce", utc=True)
        .dt.tz_convert("Europe/Istanbul")
        .dt.tz_localize(None)
    )


def _empty_stats(total_in_db: int, **extra: int) -> SyncStats:
    """Build the canonical "no work done" stats payload."""
    stats: SyncStats = {
        "fetched": 0,
        "inserted": 0,
        "unchanged": 0,
        "total_in_db": int(total_in_db),
    }
    stats.update(extra)
    return stats


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
def ensure_pp_list_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f'''
        CREATE TABLE IF NOT EXISTS "{PP_LIST_TABLE}" (
            id BIGINT PRIMARY KEY,
            name VARCHAR,
            eic VARCHAR,
            shortName VARCHAR,
            resourceType VARCHAR,
            createdAt TIMESTAMP NOT NULL,
            modifiedAt TIMESTAMP,
            status VARCHAR
        )
        '''
    )


def ensure_mcp_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f'''
        CREATE TABLE IF NOT EXISTS "{MCP_TABLE}" (
            id BIGINT PRIMARY KEY,
            date TIMESTAMP NOT NULL UNIQUE,
            price DOUBLE,
            priceUsd DOUBLE,
            priceEur DOUBLE,
            createdAt TIMESTAMP NOT NULL
        )
        '''
    )


def ensure_rt_gen_table(con: duckdb.DuckDBPyConnection) -> None:
    # Schema migration: an earlier version of this table did not include the
    # ``ppId`` column and used ``date`` alone as the unique key. The legacy
    # rows were nationwide aggregates that cannot be reconciled with the
    # per-plant key, so drop and recreate. rt-gen is cheap to refetch.
    existing_cols = {
        r[0].lower()
        for r in con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = ?",
            [RT_GEN_TABLE],
        ).fetchall()
    }
    if existing_cols and "ppid" not in existing_cols:
        con.execute(f'DROP TABLE "{RT_GEN_TABLE}"')
    value_cols_ddl = ",\n            ".join(f"{c} DOUBLE" for c in RT_GEN_VALUE_COLS)
    con.execute(
        f'''
        CREATE TABLE IF NOT EXISTS "{RT_GEN_TABLE}" (
            id BIGINT PRIMARY KEY,
            ppId BIGINT NOT NULL,
            date TIMESTAMP NOT NULL,
            {value_cols_ddl},
            createdAt TIMESTAMP NOT NULL,
            UNIQUE (ppId, date)
        )
        '''
    )


# ---------------------------------------------------------------------------
# pp-list sync
# ---------------------------------------------------------------------------
def _infer_resource_type(name: str, fuel_map: dict[str, str]) -> str:
    upper = name.upper()
    for key, val in fuel_map.items():
        if key in upper:
            return val
    return "Other"


def sync_pp_list(
    fuel_map: dict[str, str],
    progress_cb: Optional[ProgressCallback] = None,
    on_rate_limit: Optional[RateLimitCallback] = None,
) -> SyncStats:
    """Fetch the EPIAS pp-list and upsert it into the local DuckDB table.

    Returns a stats dict with ``fetched``, ``inserted``, ``updated``,
    ``deleted``, ``unchanged``, ``total_in_db``.
    """
    _step(progress_cb, 0.05, "Connecting to EPIAS API…")
    eptr = EPTR2(use_dotenv=True, recycle_tgt=True)

    _step(progress_cb, 0.20, "Fetching power plant list (pp-list)…")
    df = call_with_retry(eptr, "pp-list", on_rate_limit=on_rate_limit)
    if df is None or df.empty:
        raise RuntimeError("EPIAS returned no power plant data.")

    _step(progress_cb, 0.50, f"Processing {len(df)} rows…")
    df = df.copy()
    df["resourceType"] = df["name"].astype(str).map(
        lambda n: _infer_resource_type(n, fuel_map)
    )
    df = df[["id", "name", "eic", "shortName", "resourceType"]]
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["id"]).drop_duplicates(subset=["id"])

    _step(progress_cb, 0.65, f"Opening DuckDB at {DB_PATH.name}…")
    with connect() as con:
        ensure_pp_list_table(con)
        con.register("incoming_pp_list", df)
        try:
            _step(progress_cb, 0.78, "Detecting and applying updates…")
            updated = con.execute(
                f'''
                UPDATE "{PP_LIST_TABLE}" AS t
                SET name = i.name,
                    eic = i.eic,
                    shortName = i.shortName,
                    resourceType = i.resourceType,
                    modifiedAt = CURRENT_TIMESTAMP,
                    status = 'ACTIVE'
                FROM incoming_pp_list AS i
                WHERE t.id = i.id
                  AND (
                       t.name         IS DISTINCT FROM i.name
                    OR t.eic          IS DISTINCT FROM i.eic
                    OR t.shortName    IS DISTINCT FROM i.shortName
                    OR t.resourceType IS DISTINCT FROM i.resourceType
                    OR t.status       IS DISTINCT FROM 'ACTIVE'
                  )
                RETURNING t.id
                '''
            ).fetchall()

            _step(progress_cb, 0.86, "Inserting new rows…")
            inserted = con.execute(
                f'''
                INSERT INTO "{PP_LIST_TABLE}"
                    (id, name, eic, shortName, resourceType, createdAt, modifiedAt, status)
                SELECT i.id, i.name, i.eic, i.shortName, i.resourceType,
                       CURRENT_TIMESTAMP, NULL, 'ACTIVE'
                FROM incoming_pp_list AS i
                WHERE i.id NOT IN (SELECT id FROM "{PP_LIST_TABLE}")
                RETURNING id
                '''
            ).fetchall()

            # Tombstone rows that disappeared from the upstream feed. Already
            # tombstoned rows are skipped so their modifiedAt stays pinned to
            # the moment the deletion was first observed.
            _step(progress_cb, 0.94, "Marking removed rows as DELETED…")
            deleted = con.execute(
                f'''
                UPDATE "{PP_LIST_TABLE}" AS t
                SET status = 'DELETED',
                    modifiedAt = CURRENT_TIMESTAMP
                WHERE t.id NOT IN (SELECT id FROM incoming_pp_list)
                  AND t.status IS DISTINCT FROM 'DELETED'
                RETURNING t.id
                '''
            ).fetchall()

            total = con.execute(
                f'SELECT COUNT(*) FROM "{PP_LIST_TABLE}"'
            ).fetchone()[0]
        finally:
            con.unregister("incoming_pp_list")

    inserted_n, updated_n, deleted_n = len(inserted), len(updated), len(deleted)
    unchanged_n = max(len(df) - inserted_n - updated_n, 0)

    _step(progress_cb, 1.0, "Sync complete.")
    return {
        "fetched": len(df),
        "inserted": inserted_n,
        "updated": updated_n,
        "deleted": deleted_n,
        "unchanged": unchanged_n,
        "total_in_db": int(total),
    }



# ---------------------------------------------------------------------------
# mcp sync
# ---------------------------------------------------------------------------
def sync_mcp(
    progress_cb: Optional[ProgressCallback] = None,
    on_rate_limit: Optional[RateLimitCallback] = None,
    on_early_exit: Optional[EarlyExitCallback] = None,
) -> SyncStats:
    """Fetch day-ahead MCP from EPIAS in 360-day chunks and append new rows.

    Resumes from the day after MAX(date) already in the table; if the table is
    empty, fetches from the launch of the Turkish day-ahead market. Only rows
    whose ``date`` timestamp is not yet stored are inserted; existing rows are
    left untouched.
    """
    _step(progress_cb, 0.02, "Connecting to local database…")
    with connect() as con:
        ensure_mcp_table(con)
        existing_max = con.execute(
            f'SELECT MAX(date) FROM "{MCP_TABLE}"'
        ).fetchone()[0]
        existing_count = con.execute(
            f'SELECT COUNT(*) FROM "{MCP_TABLE}"'
        ).fetchone()[0]

    end_date = _yesterday()
    start_date = (
        DEFAULT_HISTORY_START
        if existing_max is None
        else existing_max.date() + timedelta(days=1)
    )

    if start_date > end_date:
        _step(progress_cb, 1.0, "Already up to date.")
        return _empty_stats(existing_count)

    _step(
        progress_cb,
        0.05,
        f"Fetching MCP from {start_date.isoformat()} to {end_date.isoformat()}…",
    )

    def _on_chunk(idx: int, total: int) -> None:
        # Map chunk fetch progress into 0.05–0.85 of the overall bar.
        frac = 0.05 + 0.80 * (idx / max(total, 1))
        _step(progress_cb, min(frac, 0.85), f"Fetched chunk {idx} / {total}…")

    df = chunked_call(
        "mcp",
        start_date,
        end_date,
        on_rate_limit=on_rate_limit,
        on_early_exit=on_early_exit,
        on_chunk=_on_chunk,
        max_empty_chunks=0,
        max_days=MCP_CHUNK_DAYS,
    )

    if df is None or df.empty:
        _step(progress_cb, 1.0, "EPIAS returned no new prices.")
        return _empty_stats(existing_count)

    _step(progress_cb, 0.88, f"Processing {len(df)} rows…")
    df = df.copy()
    for col in ("priceUsd", "priceEur"):
        if col not in df.columns:
            df[col] = pd.NA
    df = df[["date", "price", "priceUsd", "priceEur"]]
    df["date"] = _normalize_timestamp_column(df["date"])
    for col in ("price", "priceUsd", "priceEur"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates(subset=["date"])

    _step(progress_cb, 0.92, "Inserting new rows into DuckDB…")
    with connect() as con:
        ensure_mcp_table(con)
        con.register("incoming_mcp", df)
        try:
            inserted = con.execute(
                f'''
                INSERT INTO "{MCP_TABLE}"
                    (id, date, price, priceUsd, priceEur, createdAt)
                SELECT
                    (SELECT COALESCE(MAX(id), 0) FROM "{MCP_TABLE}")
                        + ROW_NUMBER() OVER (ORDER BY i.date),
                    i.date, i.price, i.priceUsd, i.priceEur,
                    CURRENT_TIMESTAMP
                FROM incoming_mcp AS i
                WHERE NOT EXISTS (
                    SELECT 1 FROM "{MCP_TABLE}" AS t
                    WHERE t.date = i.date
                )
                RETURNING id
                '''
            ).fetchall()
            total = con.execute(
                f'SELECT COUNT(*) FROM "{MCP_TABLE}"'
            ).fetchone()[0]
        finally:
            con.unregister("incoming_mcp")

    inserted_n = len(inserted)
    _step(progress_cb, 1.0, "Sync complete.")
    return {
        "fetched": len(df),
        "inserted": inserted_n,
        "unchanged": max(len(df) - inserted_n, 0),
        "total_in_db": int(total),
    }


# ---------------------------------------------------------------------------
# rt-gen sync
# ---------------------------------------------------------------------------
def _normalize_rt_gen_df(df: pd.DataFrame, pp_id: int) -> pd.DataFrame:
    df = df.copy()
    for col in RT_GEN_VALUE_COLS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[["date", *RT_GEN_VALUE_COLS]]
    df["date"] = _normalize_timestamp_column(df["date"])
    for col in RT_GEN_VALUE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates(subset=["date"])
    df["ppId"] = int(pp_id)
    return df


def _insert_rt_gen_rows(
    con: duckdb.DuckDBPyConnection, df: pd.DataFrame
) -> int:
    cols_csv = ", ".join(RT_GEN_VALUE_COLS)
    i_cols_csv = ", ".join(f"i.{c}" for c in RT_GEN_VALUE_COLS)
    con.register("incoming_rt_gen", df)
    try:
        inserted = con.execute(
            f'''
            INSERT INTO "{RT_GEN_TABLE}"
                (id, ppId, date, {cols_csv}, createdAt)
            SELECT
                (SELECT COALESCE(MAX(id), 0) FROM "{RT_GEN_TABLE}")
                    + ROW_NUMBER() OVER (ORDER BY i.date),
                i.ppId, i.date, {i_cols_csv},
                CURRENT_TIMESTAMP
            FROM incoming_rt_gen AS i
            WHERE NOT EXISTS (
                SELECT 1 FROM "{RT_GEN_TABLE}" AS t
                WHERE t.ppId = i.ppId AND t.date = i.date
            )
            RETURNING id
            '''
        ).fetchall()
    finally:
        con.unregister("incoming_rt_gen")
    return len(inserted)


def sync_rt_gen_for_plant(
    pp_id: int,
    progress_cb: Optional[ProgressCallback] = None,
    on_rate_limit: Optional[RateLimitCallback] = None,
    on_early_exit: Optional[EarlyExitCallback] = None,
) -> SyncStats:
    """Incrementally sync rt-gen for a single plant into the local DuckDB table.

    Resumes from the day after that plant's MAX(date) and walks forward to
    yesterday.
    """
    _step(progress_cb, 0.02, "Connecting to local database…")
    with connect() as con:
        ensure_rt_gen_table(con)
        plant_max = con.execute(
            f'SELECT MAX(date) FROM "{RT_GEN_TABLE}" WHERE ppId = ?',
            [int(pp_id)],
        ).fetchone()[0]
        existing_count = con.execute(
            f'SELECT COUNT(*) FROM "{RT_GEN_TABLE}" WHERE ppId = ?',
            [int(pp_id)],
        ).fetchone()[0]

    end_date = _yesterday()
    start_date = (
        DEFAULT_HISTORY_START
        if plant_max is None
        else plant_max.date() + timedelta(days=1)
    )

    if start_date > end_date:
        _step(progress_cb, 1.0, "Already up to date.")
        return _empty_stats(existing_count)

    _step(
        progress_cb,
        0.10,
        f"Fetching rt-gen for pp_id={pp_id} from {start_date.isoformat()} "
        f"to {end_date.isoformat()}…",
    )

    def _on_chunk(idx: int, total: int) -> None:
        frac = 0.10 + 0.75 * (idx / max(total, 1))
        _step(progress_cb, min(frac, 0.85), f"Fetched chunk {idx} / {total}…")

    df = chunked_call(
        "rt-gen",
        start_date,
        end_date,
        on_rate_limit=on_rate_limit,
        on_early_exit=on_early_exit,
        on_chunk=_on_chunk,
        max_empty_chunks=1,
        max_days=RT_GEN_MAX_DAYS,
        pp_id=int(pp_id),
    )

    if df is None or df.empty:
        _step(progress_cb, 1.0, "EPIAS returned no new generation rows.")
        return _empty_stats(existing_count)

    _step(progress_cb, 0.88, f"Processing {len(df)} rows…")
    df = _normalize_rt_gen_df(df, pp_id)

    _step(progress_cb, 0.92, "Inserting new rows into DuckDB…")
    with connect() as con:
        ensure_rt_gen_table(con)
        inserted_n = _insert_rt_gen_rows(con, df)
        total_for_plant = con.execute(
            f'SELECT COUNT(*) FROM "{RT_GEN_TABLE}" WHERE ppId = ?',
            [int(pp_id)],
        ).fetchone()[0]

    _step(progress_cb, 1.0, "Sync complete.")
    return {
        "fetched": len(df),
        "inserted": inserted_n,
        "unchanged": max(len(df) - inserted_n, 0),
        "total_in_db": int(total_for_plant),
    }



# ---------------------------------------------------------------------------
# Read paths
# ---------------------------------------------------------------------------
def _db_exists() -> bool:
    """Check if database has data.

    For local DuckDB: checks if file exists.
    For Motherduck: always returns True (connection handles existence).
    """
    md_url = os.environ.get("MOTHERDUCK_URL")
    if md_url:
        return True
    return DB_PATH.exists()


def load_pp_list() -> pd.DataFrame:
    if not _db_exists():
        return pd.DataFrame()
    with connect() as con:
        if not _table_exists(con, PP_LIST_TABLE):
            return pd.DataFrame()
        return con.execute(
            f'SELECT id, name, eic, "shortName", "resourceType" '
            f'FROM "{PP_LIST_TABLE}" '
            f"WHERE status = 'ACTIVE' "
            f'ORDER BY "shortName"'
        ).fetchdf()


def load_rt_gen(pp_id: int, start_date: date, end_date: date) -> pd.DataFrame:
    if not _db_exists():
        return pd.DataFrame()
    with connect() as con:
        if not _table_exists(con, RT_GEN_TABLE):
            return pd.DataFrame()
        return con.execute(
            f'SELECT date, total FROM "{RT_GEN_TABLE}" '
            f"WHERE ppId = ? AND date >= ? AND date < ? "
            f"ORDER BY date",
            [int(pp_id), start_date, end_date + timedelta(days=1)],
        ).fetchdf()


def get_max_generation_for_plant(pp_id: int) -> float | None:
    """Return the maximum total generation for a plant from all historical rt-gen data."""
    if not _db_exists():
        return None
    with connect() as con:
        if not _table_exists(con, RT_GEN_TABLE):
            return None
        result = con.execute(
            f'SELECT MAX(total) FROM "{RT_GEN_TABLE}" WHERE ppId = ?',
            [int(pp_id)],
        ).fetchone()[0]
        return float(result) if result is not None else None


def load_mcp(start_date: date, end_date: date) -> pd.DataFrame:
    if not _db_exists():
        return pd.DataFrame()
    with connect() as con:
        if not _table_exists(con, MCP_TABLE):
            return pd.DataFrame()
        return con.execute(
            f'SELECT date, priceEur AS price FROM "{MCP_TABLE}" '
            f"WHERE date >= ? AND date < ? "
            f"ORDER BY date",
            [start_date, end_date + timedelta(days=1)],
        ).fetchdf()

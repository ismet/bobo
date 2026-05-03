"""Helpers for calling the EPIAS Transparency Platform via ``eptr2``.

Two thin layers:

* ``call_with_retry`` — invoke a single endpoint with exponential backoff on
  HTTP 429 (rate limit) responses.
* ``chunked_call`` — split a date range into windows the API will accept, walk
  backwards from ``end`` to ``start``, and concatenate the per-chunk frames.
"""

import logging
import time
from datetime import date, timedelta
from typing import Any, Callable, Optional

import pandas as pd
from eptr2 import EPTR2

logger = logging.getLogger(__name__)

# Maximum window allowed by the rt-gen endpoint (server enforces 3 MONTH).
# We use 89 days to stay safely under the limit.
RT_GEN_MAX_DAYS = 89

# Gateway throttles at ~80 req/min; pace requests below that ceiling.
_CHUNK_REQUEST_INTERVAL = 0.1
# Retry budget for 429 responses with exponential backoff.
_RATE_LIMIT_MAX_RETRIES = 5
_RATE_LIMIT_BASE_DELAY = 2.0

RateLimitCallback = Callable[[float, int], None]
EarlyExitCallback = Callable[[int], None]
ChunkCallback = Callable[[int, int], None]


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc)
    return "429" in msg or "Too Many Requests" in msg


def _safe_invoke(cb: Optional[Callable[..., Any]], *args: Any) -> None:
    """Call ``cb`` with ``args``; swallow and log any exception it raises.

    UI callbacks (Streamlit toasts, progress bars) must never break the data
    pipeline if they fail.
    """
    if cb is None:
        return
    try:
        cb(*args)
    except Exception:
        logger.debug("callback %r raised; ignoring", cb, exc_info=True)


def call_with_retry(
    eptr: EPTR2,
    endpoint: str,
    on_rate_limit: Optional[RateLimitCallback] = None,
    **kwargs: Any,
) -> Any:
    """Invoke ``eptr.call(endpoint, **kwargs)`` with exponential backoff on 429."""
    for attempt in range(_RATE_LIMIT_MAX_RETRIES):
        try:
            return eptr.call(endpoint, **kwargs)
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < _RATE_LIMIT_MAX_RETRIES - 1:
                delay = _RATE_LIMIT_BASE_DELAY * (2 ** attempt)
                _safe_invoke(on_rate_limit, delay, attempt + 1)
                time.sleep(delay)
                continue
            raise
    # Defensive: every iteration above either returns or raises.
    raise RuntimeError("retry loop exhausted without return or exception")


def chunked_call(
    endpoint: str,
    start: date,
    end: date,
    on_rate_limit: Optional[RateLimitCallback] = None,
    on_early_exit: Optional[EarlyExitCallback] = None,
    on_chunk: Optional[ChunkCallback] = None,
    max_empty_chunks: int = 3,
    max_days: int = RT_GEN_MAX_DAYS,
    **kwargs: Any,
) -> pd.DataFrame:
    """Fetch ``endpoint`` in chunks, iterating from ``end`` back to ``start``.

    Walking backward in time prioritizes recent data: as soon as we detect we
    have stepped past the historical edge of available data
    (``max_empty_chunks`` consecutive empty responses) the loop terminates.
    Set ``max_empty_chunks=0`` to disable the early-exit guard. Frames are
    reversed before concatenation so the returned DataFrame is chronologically
    ordered.
    """
    eptr = EPTR2(use_dotenv=True, recycle_tgt=True)
    frames: list[pd.DataFrame] = []
    consecutive_empty = 0
    chunk_end = end
    first_request = True
    # Upper-bound estimate for progress reporting; early exit may finish sooner.
    span_days = (end - start).days + 1
    chunk_span = max_days + 1
    total_chunks = max(1, (span_days + chunk_span - 1) // chunk_span)
    chunk_index = 0
    while chunk_end >= start:
        chunk_start = max(chunk_end - timedelta(days=max_days), start)
        if not first_request:
            time.sleep(_CHUNK_REQUEST_INTERVAL)
        first_request = False

        df_chunk = call_with_retry(
            eptr,
            endpoint,
            on_rate_limit=on_rate_limit,
            start_date=chunk_start.isoformat(),
            end_date=chunk_end.isoformat(),
            **kwargs,
        )

        chunk_index += 1
        _safe_invoke(on_chunk, chunk_index, total_chunks)

        if df_chunk is not None and not df_chunk.empty:
            frames.append(df_chunk)
            # Reset on data so small intermittent gaps don't kill the fetch.
            consecutive_empty = 0
        else:
            consecutive_empty += 1
            if max_empty_chunks > 0 and consecutive_empty >= max_empty_chunks:
                _safe_invoke(on_early_exit, consecutive_empty)
                break
        chunk_end = chunk_start - timedelta(days=1)
    if not frames:
        return pd.DataFrame()
    # Walked end → start, so the first frame is the most recent. Reverse for
    # chronological order before concatenation.
    frames.reverse()
    return pd.concat(frames, ignore_index=True)


# Underscore aliases preserved for backwards compatibility with existing tests
# and callers; new code should prefer the public names above.
_call_with_retry = call_with_retry
_chunked_call = chunked_call

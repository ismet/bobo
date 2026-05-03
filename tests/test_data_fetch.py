from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import data_fetch
from data_fetch import _call_with_retry, _chunked_call, _is_rate_limit_error


def _make_eptr_with_calls(call_side_effect):
    eptr = MagicMock()
    eptr.call.side_effect = call_side_effect
    return eptr


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(data_fetch.time, "sleep", lambda s: sleeps.append(s))
    return sleeps


def test_is_rate_limit_error_detects_429():
    assert _is_rate_limit_error(Exception("Request failed with status code: 429"))
    assert _is_rate_limit_error(Exception("Too Many Requests"))
    assert not _is_rate_limit_error(Exception("Request failed with status code: 500"))


def test_chunked_call_concatenates_chunks(_no_real_sleep):
    # Reverse iteration calls the most recent chunk first, so side_effect[0]
    # corresponds to the chronologically latest chunk. The result must still
    # be chronologically ordered after reversal + concat.
    df_recent = pd.DataFrame({"v": [2]})
    df_old = pd.DataFrame({"v": [1]})
    eptr = _make_eptr_with_calls([df_recent, df_old])
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 6, 1))
    assert eptr.call.call_count == 2
    assert list(result["v"]) == [1, 2]


def test_chunked_call_iterates_in_reverse_chronological_order(_no_real_sleep):
    captured = []

    def record(endpoint, **kwargs):
        captured.append((kwargs["start_date"], kwargs["end_date"]))
        return pd.DataFrame({"v": [len(captured)]})

    eptr = MagicMock()
    eptr.call.side_effect = record
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 9, 26))
    # Exactly 3 chunks, requested newest → oldest.
    assert [c[1] for c in captured] == ["2024-09-26", "2024-06-28", "2024-03-30"]
    assert [c[0] for c in captured] == ["2024-06-29", "2024-03-31", "2024-01-01"]


def test_chunked_call_paces_requests_between_chunks(_no_real_sleep):
    eptr = _make_eptr_with_calls([pd.DataFrame({"v": [1]})] * 3)
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 9, 1))
    # Three chunks → two pacing sleeps of _CHUNK_REQUEST_INTERVAL.
    pacing_sleeps = [s for s in _no_real_sleep if s == data_fetch._CHUNK_REQUEST_INTERVAL]
    assert len(pacing_sleeps) == 2


def test_chunked_call_retries_on_429_then_succeeds(_no_real_sleep):
    df_ok = pd.DataFrame({"v": [42]})
    eptr = _make_eptr_with_calls([
        Exception("Request failed with status code: 429\nrate limited"),
        df_ok,
    ])
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 1, 5))
    assert eptr.call.call_count == 2
    assert list(result["v"]) == [42]
    # Backoff sleep of base_delay * 2**0 == 2.0 must have been issued.
    assert data_fetch._RATE_LIMIT_BASE_DELAY in _no_real_sleep


def test_chunked_call_invokes_rate_limit_callback(_no_real_sleep):
    df_ok = pd.DataFrame({"v": [1]})
    eptr = _make_eptr_with_calls([
        Exception("Request failed with status code: 429"),
        Exception("Request failed with status code: 429"),
        df_ok,
    ])
    notifications = []

    def cb(delay, attempt):
        notifications.append((delay, attempt))

    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        _chunked_call(
            "rt-gen", date(2024, 1, 1), date(2024, 1, 5), on_rate_limit=cb
        )
    assert notifications == [
        (data_fetch._RATE_LIMIT_BASE_DELAY * 1, 1),
        (data_fetch._RATE_LIMIT_BASE_DELAY * 2, 2),
    ]


def test_chunked_call_callback_exceptions_are_swallowed(_no_real_sleep):
    df_ok = pd.DataFrame({"v": [1]})
    eptr = _make_eptr_with_calls([
        Exception("Request failed with status code: 429"),
        df_ok,
    ])

    def bad_cb(delay, attempt):
        raise RuntimeError("toast failure")

    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call(
            "rt-gen", date(2024, 1, 1), date(2024, 1, 5), on_rate_limit=bad_cb
        )
    assert list(result["v"]) == [1]


def test_chunked_call_propagates_after_exhausted_retries(_no_real_sleep):
    err = Exception("Request failed with status code: 429")
    eptr = _make_eptr_with_calls([err] * data_fetch._RATE_LIMIT_MAX_RETRIES)
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        with pytest.raises(Exception, match="429"):
            _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 1, 5))
    assert eptr.call.call_count == data_fetch._RATE_LIMIT_MAX_RETRIES


def test_chunked_call_propagates_non_429_immediately(_no_real_sleep):
    err = Exception("Request failed with status code: 500")
    eptr = _make_eptr_with_calls([err])
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        with pytest.raises(Exception, match="500"):
            _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 1, 5))
    assert eptr.call.call_count == 1


def test_chunked_call_returns_empty_frame_when_no_data(_no_real_sleep):
    eptr = _make_eptr_with_calls([pd.DataFrame(), pd.DataFrame()])
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 6, 1))
    assert result.empty


def test_chunked_call_passes_endpoint_and_kwargs(_no_real_sleep):
    eptr = _make_eptr_with_calls([pd.DataFrame({"v": [1]})])
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        _chunked_call("rt-gen", date(2024, 1, 1), date(2024, 1, 5), pp_id=123)
    args, kwargs = eptr.call.call_args
    assert args == ("rt-gen",)
    assert kwargs["pp_id"] == 123
    assert kwargs["start_date"] == "2024-01-01"
    assert kwargs["end_date"] == "2024-01-05"



def test_chunked_call_early_exits_after_consecutive_empty_chunks(_no_real_sleep):
    # Long range with only empties — must stop after max_empty_chunks calls.
    eptr = _make_eptr_with_calls([pd.DataFrame()] * 20)
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call(
            "rt-gen", date(2015, 1, 1), date(2020, 12, 31), max_empty_chunks=3
        )
    assert eptr.call.call_count == 3
    assert result.empty


def test_chunked_call_does_not_early_exit_on_intermittent_gaps(_no_real_sleep):
    # Reverse iteration with reset-on-data: a gap shorter than
    # max_empty_chunks between two data chunks must not kill the fetch.
    # Chronological order: data(1), data(2), empty, empty, data(3).
    # Reverse call order:  data(3), empty,    empty, data(2), data(1).
    eptr = _make_eptr_with_calls([
        pd.DataFrame({"v": [3]}),  # most-recent chunk
        pd.DataFrame(),            # gap (counter -> 1)
        pd.DataFrame(),            # gap (counter -> 2; below threshold 3)
        pd.DataFrame({"v": [2]}),  # data resets counter
        pd.DataFrame({"v": [1]}),  # oldest chunk
    ])
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        # 5 × 90-day chunks span 2024-01-01 → 2025-03-25.
        result = _chunked_call(
            "rt-gen", date(2024, 1, 1), date(2025, 3, 25), max_empty_chunks=3
        )
    assert eptr.call.call_count == 5
    # Frames are reversed before concat -> output is chronologically sorted.
    assert list(result["v"]) == [1, 2, 3]


def test_chunked_call_early_exit_after_data_then_consecutive_empties(_no_real_sleep):
    # Reverse iteration: once we have walked past the historical edge of the
    # data (max_empty_chunks consecutive empties after the last data chunk),
    # the loop must stop even though earlier (older) chunks have not been
    # requested yet.
    eptr = _make_eptr_with_calls([
        pd.DataFrame({"v": [1]}),  # most-recent chunk: data
        pd.DataFrame(),            # counter -> 1
        pd.DataFrame(),            # counter -> 2
        pd.DataFrame(),            # counter -> 3 -> exit
        pd.DataFrame({"v": [99]}), # must NOT be reached
    ])
    notifications = []
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call(
            "rt-gen",
            date(2024, 1, 1),
            date(2025, 3, 25),
            max_empty_chunks=3,
            on_early_exit=lambda n: notifications.append(n),
        )
    assert eptr.call.call_count == 4
    assert list(result["v"]) == [1]
    assert notifications == [3]


def test_chunked_call_early_exit_disabled_with_zero_threshold(_no_real_sleep):
    # 2024-01-01 → 2024-12-25 spans exactly 4 × 90-day chunks; with
    # max_empty_chunks=0 the feature is disabled and every chunk must be
    # requested even though they are all empty.
    eptr = _make_eptr_with_calls([pd.DataFrame()] * 4)
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call(
            "rt-gen", date(2024, 1, 1), date(2024, 12, 25), max_empty_chunks=0
        )
    assert eptr.call.call_count == 4
    assert result.empty


def test_chunked_call_early_exit_invokes_callback(_no_real_sleep):
    eptr = _make_eptr_with_calls([pd.DataFrame()] * 10)
    notifications = []
    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        _chunked_call(
            "rt-gen",
            date(2015, 1, 1),
            date(2020, 12, 31),
            max_empty_chunks=3,
            on_early_exit=lambda n: notifications.append(n),
        )
    assert notifications == [3]


def test_chunked_call_early_exit_callback_exceptions_are_swallowed(_no_real_sleep):
    eptr = _make_eptr_with_calls([pd.DataFrame()] * 10)

    def bad_cb(n):
        raise RuntimeError("toast failure")

    with patch.object(data_fetch, "EPTR2", return_value=eptr):
        result = _chunked_call(
            "rt-gen",
            date(2015, 1, 1),
            date(2020, 12, 31),
            max_empty_chunks=3,
            on_early_exit=bad_cb,
        )
    assert eptr.call.call_count == 3
    assert result.empty


def test_call_with_retry_returns_first_success(_no_real_sleep):
    eptr = _make_eptr_with_calls([pd.DataFrame({"v": [1]})])
    result = _call_with_retry(eptr, "pp-list")
    assert eptr.call.call_count == 1
    assert list(result["v"]) == [1]


def test_call_with_retry_retries_on_429_then_succeeds(_no_real_sleep):
    df = pd.DataFrame({"v": [1]})
    eptr = _make_eptr_with_calls([
        Exception("Request failed with status code: 429"),
        Exception("Request failed with status code: 429"),
        df,
    ])
    notifications = []
    result = _call_with_retry(
        eptr, "pp-list", on_rate_limit=lambda d, a: notifications.append((d, a))
    )
    assert eptr.call.call_count == 3
    assert list(result["v"]) == [1]
    assert notifications == [
        (data_fetch._RATE_LIMIT_BASE_DELAY, 1),
        (data_fetch._RATE_LIMIT_BASE_DELAY * 2, 2),
    ]


def test_call_with_retry_propagates_non_429(_no_real_sleep):
    eptr = _make_eptr_with_calls([Exception("Request failed with status code: 500")])
    with pytest.raises(Exception, match="500"):
        _call_with_retry(eptr, "pp-list")
    assert eptr.call.call_count == 1


def test_call_with_retry_propagates_after_exhausted_retries(_no_real_sleep):
    err = Exception("Request failed with status code: 429")
    eptr = _make_eptr_with_calls([err] * data_fetch._RATE_LIMIT_MAX_RETRIES)
    with pytest.raises(Exception, match="429"):
        _call_with_retry(eptr, "pp-list")
    assert eptr.call.call_count == data_fetch._RATE_LIMIT_MAX_RETRIES


def test_call_with_retry_forwards_kwargs(_no_real_sleep):
    eptr = _make_eptr_with_calls([pd.DataFrame({"v": [1]})])
    _call_with_retry(eptr, "lic-pp-list", start_date="2024-01-01", end_date="2024-12-31")
    args, kwargs = eptr.call.call_args
    assert args == ("lic-pp-list",)
    assert kwargs == {"start_date": "2024-01-01", "end_date": "2024-12-31"}

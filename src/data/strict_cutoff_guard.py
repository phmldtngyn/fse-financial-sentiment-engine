"""Strict HOSE ATC (14:45 ICT) news-to-session alignment and look-ahead leakage guard.

Wraps ``src/data/market_calendar.py`` so every news record is deterministically mapped
to its earliest tradable session under Vietnam exchange hours (HOSE ATC closes at 14:45).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Set
from zoneinfo import ZoneInfo

import pandas as pd

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

try:
    from src.data.market_calendar import assign_session as _repo_assign_session
    from src.data.market_calendar import load_holidays as _repo_load_holidays
except Exception:  # pragma: no cover - standalone fallback when tested outside repo root
    _repo_assign_session = None
    _repo_load_holidays = None


@dataclass
class LookaheadAuditReport:
    """Audit summary verifying whether any news timestamps risk look-ahead leakage."""

    total_rows: int
    missing_time_component_rows: int
    after_atc_shifted_rows: int
    weekend_or_holiday_shifted_rows: int
    invalid_timestamp_rows: int
    passed: bool


def _fallback_is_trading_day(day: dt.date, holidays: Set[dt.date]) -> bool:
    return day.weekday() < 5 and day not in holidays


def _fallback_next_trading_day(day: dt.date, holidays: Set[dt.date]) -> dt.date:
    cur = day + dt.timedelta(days=1)
    while not _fallback_is_trading_day(cur, holidays):
        cur += dt.timedelta(days=1)
    return cur


def assign_strict_vn_session(
    published_at: object,
    cutoff_hour: int = 14,
    cutoff_minute: int = 45,
    holidays: Optional[Set[dt.date]] = None,
) -> Optional[dt.date]:
    """Map a publication timestamp to its effective VN trading session using strict 14:45 ATC cutoff."""
    if pd.isna(published_at):
        return None
    ts = pd.Timestamp(published_at)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(VN_TZ)
    py_dt = ts.to_pydatetime().replace(tzinfo=None)

    if _repo_assign_session is not None:
        return _repo_assign_session(
            py_dt,
            cutoff_hour=cutoff_hour,
            cutoff_minute=cutoff_minute,
            holidays=holidays,
        )

    hols = holidays or set()
    d = py_dt.date()
    after_cutoff = (py_dt.hour, py_dt.minute) >= (cutoff_hour, cutoff_minute)
    if not _fallback_is_trading_day(d, hols) or after_cutoff:
        return _fallback_next_trading_day(d, hols)
    return d


def align_news_dataframe_strict(
    df: pd.DataFrame,
    ts_col: str = "published_at",
    out_col: str = "trade_date",
    cutoff_hour: int = 14,
    cutoff_minute: int = 45,
    holidays_path: str | Path = "config/holidays_vn.yaml",
    strict_missing_time_policy: str = "shift_next_day",
) -> tuple[pd.DataFrame, LookaheadAuditReport]:
    """Align news records to trading sessions with strict 14:45 ATC cutoff and leakage audit."""
    out = df.copy()
    holidays: Set[dt.date] = set()
    if _repo_load_holidays is not None and Path(holidays_path).exists():
        holidays = _repo_load_holidays(holidays_path)

    try:
        parsed = pd.to_datetime(out[ts_col], format="mixed", errors="coerce")
    except TypeError:
        parsed = pd.to_datetime(out[ts_col], errors="coerce")

    invalid_rows = int(parsed.isna().sum())

    # Detect date-only strings (exact 00:00:00 time component)
    has_midnight_only = (
        parsed.notna()
        & (parsed.dt.hour == 0)
        & (parsed.dt.minute == 0)
        & (parsed.dt.second == 0)
    )
    missing_time_rows = int(has_midnight_only.sum())

    effective_dates: list[Optional[str]] = []
    after_atc_shifted = 0
    weekend_hol_shifted = 0

    for raw_ts, is_date_only in zip(parsed, has_midnight_only):
        if pd.isna(raw_ts):
            effective_dates.append(None)
            continue

        ts_local = raw_ts.tz_convert(VN_TZ) if raw_ts.tzinfo is not None else raw_ts
        orig_date = ts_local.date()

        if is_date_only and strict_missing_time_policy == "shift_next_day":
            eff = _fallback_next_trading_day(orig_date, holidays)
            after_atc_shifted += 1
        else:
            eff = assign_strict_vn_session(
                ts_local,
                cutoff_hour=cutoff_hour,
                cutoff_minute=cutoff_minute,
                holidays=holidays,
            )
            if eff is not None and eff > orig_date:
                if not _fallback_is_trading_day(orig_date, holidays):
                    weekend_hol_shifted += 1
                else:
                    after_atc_shifted += 1

        effective_dates.append(eff.isoformat() if eff is not None else None)

    out[out_col] = effective_dates
    passed = invalid_rows == 0 and (
        missing_time_rows == 0 or strict_missing_time_policy == "shift_next_day"
    )
    report = LookaheadAuditReport(
        total_rows=len(out),
        missing_time_component_rows=missing_time_rows,
        after_atc_shifted_rows=after_atc_shifted,
        weekend_or_holiday_shifted_rows=weekend_hol_shifted,
        invalid_timestamp_rows=invalid_rows,
        passed=passed,
    )
    return out, report

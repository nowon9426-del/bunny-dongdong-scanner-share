from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache

import pandas as pd
from exchange_calendars.exchange_calendar_xkrx import XKRXExchangeCalendar


_MARKETS = {"US": "XNYS", "KR": "XKRX"}
_WEEK = "W-FRI"
_OHLCV = dict(open="first", high="max", low="min", close="last", volume="sum")


class KoreaExchangeCalendar(XKRXExchangeCalendar):
    @classmethod
    def precomputed_holidays(cls):
        # KRX press release dated 2026-05-20 confirmed both closures.
        return [*super().precomputed_holidays(), pd.Timestamp("2026-06-03"), pd.Timestamp("2026-07-17")]


@lru_cache(maxsize=2)
def exchange_calendar(country: str):
    import exchange_calendars as calendars

    if country == "KR":
        return KoreaExchangeCalendar(start="2000-01-01")
    return calendars.get_calendar(_MARKETS[country], start="2000-01-01")


def _label(value) -> pd.Timestamp:
    return pd.Timestamp(value).tz_localize(None).normalize()


def _session_index(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(values).tz_localize(None).as_unit("ns")


def sessions(country: str, start, end) -> pd.DatetimeIndex:
    return _session_index(exchange_calendar(country).sessions_in_range(_label(start), _label(end)))


def latest_closed_session(country: str, now=None) -> pd.Timestamp:
    calendar = exchange_calendar(country)
    if now is None:
        now = pd.Timestamp.now(tz=calendar.tz)
    else:
        now = pd.Timestamp(now)
        now = now.tz_localize(calendar.tz) if now.tz is None else now.tz_convert(calendar.tz)
    session = calendar.date_to_session(_label(now), direction="previous")
    if calendar.session_close(session) > now:
        session = calendar.previous_session(session)
    return _label(session)


def week_end_sessions(country: str, start, end) -> pd.DatetimeIndex:
    first, last = _label(start), _label(end)
    trading_days = sessions(country, first.to_period(_WEEK).start_time, last.to_period(_WEEK).end_time)
    final = trading_days.to_series().groupby(trading_days.to_period(_WEEK)).last()
    return pd.DatetimeIndex(final[(final >= first) & (final <= last)], name="date")


def is_week_end(country: str, session) -> bool:
    day = _label(session)
    return day in week_end_sessions(country, day, day)


def completed_weekly(frame: pd.DataFrame, country: str, as_of=None) -> pd.DataFrame:
    """Aggregate verified exchange weeks, using the date of their last session."""
    if frame.empty:
        return frame.copy()
    daily = frame.copy()
    daily.index = _session_index(daily.index).normalize()
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()
    last = daily.index[-1]
    if as_of is not None:
        # A date alone represents that day's completed data; times respect the actual close.
        date_only = isinstance(as_of, date) and not isinstance(as_of, datetime)
        date_only |= isinstance(as_of, str) and len(as_of) == 10
        last = min(last, _label(as_of) if date_only else latest_closed_session(country, as_of))
    first = daily.index[0]
    if last < first:
        return daily.iloc[:0]
    schedule = sessions(country, first.to_period(_WEEK).start_time, last.to_period(_WEEK).end_time)
    daily = daily.loc[daily.index.intersection(schedule)]
    labelled = daily.loc[:last].groupby(daily.loc[:last].index.to_period(_WEEK))
    rules = {**_OHLCV, **{f"raw_{column}": rule for column, rule in _OHLCV.items()}}
    if "split_ratio" in daily:
        rules["split_ratio"] = "prod"
    if "split_factor" in daily:
        rules["split_factor"] = "last"
    weekly = labelled.agg({column: rule for column, rule in rules.items() if column in daily})
    schedule_groups = schedule.to_series().groupby(schedule.to_period(_WEEK))
    final = schedule_groups.last().reindex(weekly.index)
    count = schedule_groups.size().reindex(weekly.index)
    keep = (final <= last) & labelled.size().eq(count)
    weekly = weekly.loc[keep]
    weekly.index = pd.DatetimeIndex(final.loc[keep], name="date")
    return weekly

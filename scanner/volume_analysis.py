"""Daily and weekly volume contraction, accumulation, and breakout evidence."""

from dataclasses import dataclass
from math import isfinite

import pandas as pd

from .vcp_detector import VCPPattern


_DEFAULTS = {
    "dryup_short": 5,
    "dryup_long": 50,
    "dryup_strong": 0.50,
    "dryup_good": 0.70,
    "dryup_normal": 0.90,
    "breakout_lookback": 50,
    "breakout_strong": 2.0,
    "breakout_confirm": 1.5,
    "breakout_weak": 1.0,
}


@dataclass(frozen=True)
class VolumeResult:
    averages: dict[int, float | None]
    weekly_averages: dict[int, float | None]
    contraction_averages: tuple[float | None, ...]
    weekly_contraction_averages: tuple[float | None, ...]
    up_volume: float | None
    down_volume: float | None
    up_down_ratio: float | None
    dryup_ratio: float | None
    dryup_rating: str
    breakout_ratio: float | None
    breakout_rating: str
    weekly_up_volume: float | None
    weekly_down_volume: float | None
    weekly_up_down_ratio: float | None
    weekly_dryup_ratio: float | None
    weekly_dryup_rating: str


def volume_settings(cfg: dict) -> dict:
    return {**_DEFAULTS, **cfg.get("volume", {})}


def _mean(series: pd.Series) -> float | None:
    value = series.mean()
    return float(value) if isfinite(value) else None


def _tail_mean(series: pd.Series, window: int) -> float | None:
    tail = series.tail(window)
    return _mean(tail) if len(tail) == window and tail.notna().all() else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or not denominator > 0:
        return None
    ratio = numerator / denominator
    return ratio if isfinite(ratio) else None


def _dryup_rating(ratio: float | None, settings: dict) -> str:
    if ratio is None:
        return "데이터 부족"
    if ratio <= settings["dryup_strong"]:
        return "매우 강함"
    if ratio <= settings["dryup_good"]:
        return "양호"
    if ratio <= settings["dryup_normal"]:
        return "보통"
    return "수축 부족"


def _breakout_rating(ratio: float | None, settings: dict) -> str:
    if ratio is None:
        return "데이터 부족"
    if ratio >= settings["breakout_strong"]:
        return "강한 거래량"
    if ratio >= settings["breakout_confirm"]:
        return "정상 거래량"
    if ratio >= settings["breakout_weak"]:
        return "약한 거래량"
    return "거래량 부족"


def _period_metrics(bars: pd.DataFrame, cfg: dict, start: pd.Timestamp | None) -> dict:
    settings = volume_settings(cfg)
    volume = bars["volume"]
    previous = volume.iloc[:-1]
    window = volume.index >= start if start is not None else volume.index.isin(volume.tail(50).index)
    change = bars["close"].diff()
    up = _mean(volume[window & change.gt(0)])
    down = _mean(volume[window & change.lt(0)])
    dryup = _ratio(_tail_mean(previous, settings["dryup_short"]), _tail_mean(previous, settings["dryup_long"]))
    return {
        "averages": {period: _tail_mean(volume, period) for period in (5, 10, 20, 50)},
        "up_volume": up,
        "down_volume": down,
        "up_down_ratio": _ratio(up, down),
        "dryup_ratio": dryup,
        "dryup_rating": _dryup_rating(dryup, settings),
    }


def breakout_volume_series(bars: pd.DataFrame, cfg: dict) -> pd.Series:
    window = volume_settings(cfg)["breakout_lookback"]
    volume = bars["volume"]
    prior_average = volume.rolling(window).mean().shift()
    return volume.div(prior_average.where(prior_average.gt(0))).rename("breakout_volume_ratio")


def analyze_volume(
    daily: pd.DataFrame, pattern: VCPPattern | None, cfg: dict, weekly: pd.DataFrame | None = None
) -> VolumeResult:
    weekly = daily.iloc[:0] if weekly is None else weekly
    start = pattern.start if pattern is not None else None
    legs = pattern.contractions if pattern is not None else ()
    weekly_periods = weekly.index.to_period("W-FRI")
    daily_averages = tuple(_mean(daily.loc[leg.high.date : leg.low.date, "volume"]) for leg in legs)
    weekly_averages = tuple(
        _mean(
            weekly.loc[
                (weekly_periods >= leg.high.date.to_period("W-FRI"))
                & (weekly_periods <= leg.low.date.to_period("W-FRI")),
                "volume",
            ]
        )
        for leg in legs
    )
    breakout = breakout_volume_series(daily, cfg)
    ratio = float(breakout.iloc[-1]) if len(breakout) and isfinite(breakout.iloc[-1]) else None
    return VolumeResult(
        **_period_metrics(daily, cfg, start),
        **{f"weekly_{key}": value for key, value in _period_metrics(weekly, cfg, start).items()},
        contraction_averages=daily_averages,
        weekly_contraction_averages=weekly_averages,
        breakout_ratio=ratio,
        breakout_rating=_breakout_rating(ratio, volume_settings(cfg)),
    )

"""Pivot setup and breakout state derived from what was known each session."""

from dataclasses import dataclass

import pandas as pd

from .trend_template import STRICT, strategy_mode
from .vcp_detector import VCPResult
from .volume_analysis import VolumeResult, breakout_volume_series, volume_settings


_DEFAULTS = {
    "watch_distance": 0.10,
    "ready_distance": 0.05,
    "strict_buy_zone": 0.03,
    "original_buy_zone": 0.05,
    "extended_distance": 0.05,
}


@dataclass(frozen=True)
class PivotResult:
    status: str
    pivot: float | None
    pivot_date: pd.Timestamp | None
    pivot_confirmed_at: pd.Timestamp | None
    breakout_date: pd.Timestamp | None
    distance: float | None
    buy_ceiling: float | None
    in_buy_zone: bool
    buyable: bool
    reason: str
    confirmed_date: pd.Timestamp | None = None


def evaluate_pivot(
    daily: pd.DataFrame,
    vcp: VCPResult,
    volume: VolumeResult,
    cfg: dict,
    mode: str = STRICT,
    *,
    trend_passed: bool = True,
    previously_triggered: bool = False,
) -> PivotResult:
    settings = {**_DEFAULTS, **cfg.get("pivot", {})}
    mode = strategy_mode(mode)
    pattern = vcp.pattern or vcp.forming
    if daily.empty or pattern is None:
        return PivotResult("INVALIDATED", None, None, None, None, None, None, False, False, "유효한 VCP 없음")
    close = daily["close"]
    current = float(close.iloc[-1])
    today = daily.index[-1]
    pivot = pattern.pivot
    distance = current / pivot - 1
    buy_zone = settings[f"{mode}_buy_zone"]
    ceiling = pivot * (1 + buy_zone)
    in_zone = pivot <= current <= ceiling
    breakout_date = None
    confirmed_date = None

    def result(status, reason, *, buyable=False):
        return PivotResult(
            status, pivot, pattern.pivot_date, pattern.pivot_confirmed_at, breakout_date,
            distance, ceiling, in_zone, buyable, reason, confirmed_date,
        )

    if pattern.forming or pattern.confirmed_at is None:
        if not trend_passed:
            return result("INVALIDATED", "Trend Template 필수 조건 미달")
        return result("FORMING", "마지막 수축 미확정")
    support = pattern.contractions[-1].low.price
    known_since = max(pattern.confirmed_at, pattern.pivot_confirmed_at)
    breaches = daily.index[close.lt(support) & (daily.index >= known_since)]
    first_breach = breaches[0] if len(breaches) else None
    crossings = close.gt(pivot) & close.shift().le(pivot) & (daily.index > known_since)
    if first_breach is not None:
        crossings &= daily.index < first_breach
    cross_dates = daily.index[crossings]
    ratios = breakout_volume_series(daily, cfg)
    # Keep the supplied same-session measurement as the source of today's ratio.
    if volume.breakout_ratio is not None:
        ratios.iloc[-1] = volume.breakout_ratio
    minimum_ratio = volume_settings(cfg)["breakout_confirm"]
    confirmed_dates = cross_dates[ratios.loc[cross_dates].ge(minimum_ratio).to_numpy()]
    if len(confirmed_dates):
        confirmed_date = breakout_date = confirmed_dates[0]
    elif len(cross_dates):
        breakout_date = cross_dates[0]
    if first_breach is not None:
        if previously_triggered or breakout_date is not None:
            return result("FAILED", "돌파 이후 마지막 수축 저점 하향 이탈")
        return result("INVALIDATED", "돌파 이전 마지막 수축 저점 하향 이탈")
    if not trend_passed:
        return result("INVALIDATED", "Trend Template 필수 조건 미달")
    if current >= pivot * (1 + settings["extended_distance"]):
        return result("EXTENDED", "Pivot 대비 추격매수 금지 가격 도달")
    if current > pivot:
        if known_since >= today:
            return result("FORMING", "당일 확정된 VCP를 같은 날 돌파 신호에 사용하지 않음")
        if len(confirmed_dates):
            reason = "종가 돌파와 직전 평균 대비 거래량 조건 확인"
            if not in_zone:
                reason += ", 매수 허용 가격 초과"
            return result("CONFIRMED", reason, buyable=in_zone)
        return result("TRIGGERED", "Pivot 위 종가에 대한 사전 확정 및 돌파 거래량 조건 미충족")
    if known_since < today and float(daily["high"].iloc[-1]) > pivot:
        return result("TRIGGERED", "장중 Pivot 돌파 후 종가 미확정")
    if current >= pivot * (1 - settings["ready_distance"]):
        return result("READY", "종가가 Pivot 및 준비 구간 이내")
    if current >= pivot * (1 - settings["watch_distance"]):
        return result("WATCH", "종가가 Pivot 감시 구간 이내")
    return result("FORMING", "유효 VCP 대비 종가가 감시 구간 아래")

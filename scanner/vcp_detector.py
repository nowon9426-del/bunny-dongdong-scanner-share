"""Volatility contractions made from causally confirmed, alternating swings."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .indicators import wilder_atr
from .trend_template import STRICT, strategy_mode


_DEFAULTS = {
    "min_weeks": 4,
    "preferred_weeks": 8,
    "max_weeks": 26,
    "min_contractions": 2,
    "ideal_contractions": 3,
    "max_contractions": 6,
    "ideal_reduction": 0.5,
    "strict_two_reduction": 0.7,
    "ideal_final_depth": 0.05,
    "strict_max_final_depth": 0.10,
    "prior_weeks": 12,
    "min_prior_advance": 0.20,
    "min_higher_lows": 0.5,
    "weekly_resistance_ratio": 0.92,
    "max_pivot_age_sessions": 55,
    "zigzag_thresholds": [0.025, 0.035, 0.05],
    "atr_multiples": [1.15, 1.5, 2.0],
    "peak_radii": [2, 3, 5],
    "peak_min_move": 0.018,
}


@dataclass(frozen=True)
class Swing:
    kind: str
    index: int
    date: pd.Timestamp
    price: float
    confirmed_index: int
    confirmed_at: pd.Timestamp


@dataclass(frozen=True)
class Contraction:
    high: Swing
    low: Swing
    depth: float
    reduction: float | None
    duration: int


@dataclass(frozen=True)
class VCPPattern:
    contractions: tuple[Contraction, ...]
    pivot: float
    pivot_date: pd.Timestamp
    pivot_confirmed_at: pd.Timestamp
    confirmed_at: pd.Timestamp | None
    start: pd.Timestamp
    base_weeks: int
    method: str
    sensitivity: float
    quality: float
    rationale: tuple[str, ...]
    forming: bool = False
    pending_depth: float | None = None
    pending_duration: int | None = None


@dataclass(frozen=True)
class VCPResult:
    pattern: VCPPattern | None
    forming: VCPPattern | None
    candidates: tuple[VCPPattern, ...]
    reasons: tuple[str, ...]


def _swing(kind, position, confirmation, high, low, dates) -> Swing:
    values = high if kind == "high" else low
    return Swing(kind, position, dates[position], float(values[position]), confirmation, dates[confirmation])


def _directional_swings(
    bars: pd.DataFrame,
    ratio: float,
    atr: np.ndarray | None = None,
) -> tuple[Swing, ...]:
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    dates = bars.index
    seeking_high = True
    extreme = 0
    result = []
    for i in range(1, len(bars)):
        if seeking_high and high[i] > high[extreme]:
            extreme = i
            continue
        if not seeking_high and low[i] < low[extreme]:
            extreme = i
            continue
        extreme_price = high[extreme] if seeking_high else low[extreme]
        threshold = ratio * (extreme_price if atr is None else atr[i])
        if not isfinite(threshold) or threshold <= 0:
            continue
        move = high[extreme] - low[i] if seeking_high else high[i] - low[extreme]
        if move >= threshold:
            result.append(_swing("high" if seeking_high else "low", extreme, i, high, low, dates))
            seeking_high = not seeking_high
            extreme = i
    return tuple(result)


def _peak_swings(bars: pd.DataFrame, radius: int, min_move: float) -> tuple[Swing, ...]:
    if radius < 1:
        raise ValueError("Peak radius must be positive.")
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    dates = bars.index
    candidates = {}
    for kind, values in (("high", high), ("low", -low)):
        for i in find_peaks(values)[0]:
            if i < radius or i + radius >= len(bars):
                continue
            vicinity = values[i - radius : i + radius + 1]
            if np.count_nonzero(vicinity >= values[i]) == 1:
                candidates.setdefault(i, []).append(kind)
    result = []
    for i, kinds in sorted(candidates.items()):
        if len(kinds) != 1:
            continue
        swing = _swing(kinds[0], int(i), int(i + radius), high, low, dates)
        if not result:
            result.append(swing)
            continue
        previous = result[-1]
        if swing.kind == previous.kind:
            # A confirmed swing remains fixed until an opposite swing is found.
            continue
        move = swing.price / previous.price - 1
        if (swing.kind == "high" and move >= min_move) or (swing.kind == "low" and move <= -min_move):
            result.append(swing)
    return tuple(result)


def find_swings(
    bars: pd.DataFrame,
    method: str,
    sensitivity: float,
    *,
    atr_period: int = 20,
    peak_min_move: float = 0.018,
) -> tuple[Swing, ...]:
    """Return swings whose right-hand confirmation bar is present in bars."""
    if bars.empty:
        return ()
    if method == "zigzag":
        return _directional_swings(bars, sensitivity)
    if method == "atr":
        return _directional_swings(bars, sensitivity, wilder_atr(bars, atr_period).to_numpy())
    if method == "scipy_peak":
        if sensitivity != int(sensitivity):
            raise ValueError("Peak radius must be a whole number.")
        return _peak_swings(bars, int(sensitivity), peak_min_move)
    raise ValueError(f"Unknown swing method: {method}")


def _contractions(swings: tuple[Swing, ...]) -> tuple[Contraction, ...]:
    result = []
    for high, low in zip(swings, swings[1:]):
        if high.kind == "high" and low.kind == "low" and 0 < low.price < high.price:
            depth = 1 - low.price / high.price
            result.append(Contraction(high, low, depth, None, low.index - high.index))
    return tuple(result)


def evaluate_contractions(
    contractions: tuple[Contraction, ...], cfg: dict, mode: str = STRICT
) -> tuple[tuple[Contraction, ...], tuple[str, ...]]:
    """Normalize depths/reductions and reject a sequence that violates VCP rules."""
    return _evaluate_contractions(
        contractions, {**_DEFAULTS, **cfg.get("vcp", {})}, strategy_mode(mode), forming=False
    )


def _evaluate_contractions(
    contractions: tuple[Contraction, ...], settings: dict, mode: str, *, forming: bool
) -> tuple[tuple[Contraction, ...], tuple[str, ...]]:
    normalized = []
    for contraction in contractions:
        if not 0 < contraction.low.price < contraction.high.price:
            return (), ("고점과 저점의 가격 순서 오류",)
        if not contraction.high.index < contraction.low.index:
            return (), ("고점과 저점의 날짜 순서 오류",)
        if normalized and normalized[-1].low.index >= contraction.high.index:
            return (), ("수축 구간이 서로 겹침",)
        depth = 1 - contraction.low.price / contraction.high.price
        reduction = 1 - depth / normalized[-1].depth if normalized else None
        normalized.append(
            Contraction(contraction.high, contraction.low, depth, reduction, contraction.low.index - contraction.high.index)
        )
    minimum = 1 if forming else settings["min_contractions"]
    if not minimum <= len(normalized) <= settings["max_contractions"]:
        return (), ("확정 수축 횟수 범위 미달",)
    if any(item.reduction <= 1e-12 for item in normalized[1:]):
        return (), ("이전 수축보다 깊거나 같은 수축",)
    if len(normalized) > 1:
        higher_lows = sum(b.low.price > a.low.price for a, b in zip(normalized, normalized[1:]))
        if higher_lows / (len(normalized) - 1) < settings["min_higher_lows"]:
            return (), ("수축 저점 상승이 충분하지 않음",)
    if mode == STRICT and not forming:
        if len(normalized) == 2 and normalized[-1].reduction < settings["strict_two_reduction"] - 1e-12:
            return (), ("Strict 2회 수축 감소율 기준 미달",)
        if normalized[-1].depth > settings["strict_max_final_depth"] + 1e-12:
            return (), ("Strict 마지막 수축 깊이 기준 초과",)
    return tuple(normalized), ()


def _weeks_between(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return end.to_period("W-FRI").ordinal - start.to_period("W-FRI").ordinal + 1


def _weekly_context(
    weekly: pd.DataFrame, first: Swing, last: pd.Timestamp, settings: dict, *, forming: bool
) -> tuple[int, float, pd.Timestamp] | None:
    weeks = _weeks_between(first.date, last)
    if weeks > settings["max_weeks"] or (not forming and weeks < settings["min_weeks"]):
        return None
    start = first.date.to_period("W-FRI").start_time
    end = last.to_period("W-FRI").end_time
    first_week = weekly.index.searchsorted(start, side="left")
    last_week = weekly.index.searchsorted(end, side="right")
    closed = weekly.iloc[first_week:last_week]
    if len(closed) < (1 if forming else settings["min_weeks"]):
        return None
    prior = weekly.iloc[max(0, first_week - settings["prior_weeks"]) : first_week]
    if len(prior) < min(3, settings["prior_weeks"]):
        return None
    prior_low = prior["low"].min()
    advance = first.price / prior_low - 1 if prior_low > 0 else 0
    if settings["min_prior_advance"] and advance < settings["min_prior_advance"]:
        return None
    # This bound links the start of the daily structure to a recent weekly resistance area.
    recent_resistance = prior["high"].tail(4).max()
    if len(prior) and first.price < settings["weekly_resistance_ratio"] * recent_resistance:
        return None
    weekly_confirmation = closed.index[0 if forming else settings["min_weeks"] - 1]
    return weeks, float(advance), weekly_confirmation


def _quality(contractions, weeks, settings) -> float:
    ideal = settings["ideal_contractions"]
    count_score = 1 / (1 + 0.35 * abs(len(contractions) - ideal))
    target = settings["ideal_reduction"]
    improvements = [max(0, 1 - abs(item.reduction - target)) for item in contractions[1:]]
    reduction_score = float(np.mean(improvements)) if improvements else 0
    depth_score = min(1, settings["ideal_final_depth"] / contractions[-1].depth)
    time_score = 1 if weeks <= settings["preferred_weeks"] else settings["preferred_weeks"] / weeks
    higher_lows = sum(b.low.price > a.low.price for a, b in zip(contractions, contractions[1:]))
    structure_score = higher_lows / (len(contractions) - 1) if len(contractions) > 1 else 0
    return (
        0.24 * count_score
        + 0.26 * reduction_score
        + 0.28 * depth_score
        + 0.12 * time_score
        + 0.10 * structure_score
    )


def _pattern(
    contractions, pivot, week_context, settings, method, sensitivity, pending_depth=None, pending_duration=None
) -> VCPPattern:
    weeks, advance, weekly_confirmation = week_context
    forming = pending_depth is not None
    structure_confirmation = max(contractions[-1].low.confirmed_at, weekly_confirmation)
    return VCPPattern(
        contractions=contractions,
        pivot=pivot.price,
        pivot_date=pivot.date,
        pivot_confirmed_at=pivot.confirmed_at,
        confirmed_at=None if forming else structure_confirmation,
        start=contractions[0].high.date,
        base_weeks=weeks,
        method=method,
        sensitivity=sensitivity,
        quality=_quality(contractions, weeks, settings),
        rationale=(
            f"{weeks}주 베이스, 확정 수축 {len(contractions)}회",
            f"베이스 이전 주봉 저점 대비 상승폭 {advance:.1%}",
            f"마지막 확정 수축 깊이 {contractions[-1].depth:.1%}",
            f"{method} 민감도 {sensitivity:g}",
        ),
        forming=forming,
        pending_depth=pending_depth,
        pending_duration=pending_duration,
    )


def _methods(settings):
    for method, key in (("zigzag", "zigzag_thresholds"), ("atr", "atr_multiples"), ("scipy_peak", "peak_radii")):
        for sensitivity in settings[key]:
            yield method, sensitivity


def detect_vcp(daily: pd.DataFrame, weekly: pd.DataFrame, cfg: dict, mode: str = STRICT) -> VCPResult:
    settings = {**_DEFAULTS, **cfg.get("vcp", {})}
    mode = strategy_mode(mode)
    if daily.empty or len(weekly) < settings["min_weeks"]:
        return VCPResult(None, None, (), ("완료된 주봉 또는 일봉 데이터 부족",))
    # Include preparation history before the longest eligible base. The prefix
    # seeds the directional states and ATR without using bars beyond the analysis date.
    bars = daily.tail(7 * settings["max_weeks"] + settings["max_pivot_age_sessions"] + 40)
    weekly = weekly.loc[:bars.index[-1]]
    atr_period = cfg.get("risk", {}).get("atr_period", 20)
    atr = wilder_atr(bars, atr_period).to_numpy() if settings["atr_multiples"] else None
    complete = []
    developing = []
    reasons = set()
    for method, sensitivity in _methods(settings):
        if method == "atr":
            swings = _directional_swings(bars, sensitivity, atr)
        else:
            swings = find_swings(bars, method, sensitivity, peak_min_move=settings["peak_min_move"])
        legs = _contractions(swings)
        for end in range(settings["min_contractions"], len(legs) + 1):
            last = legs[end - 1]
            if len(bars) - 1 - last.low.confirmed_index > settings["max_pivot_age_sessions"]:
                continue
            for count in range(settings["min_contractions"], min(end, settings["max_contractions"]) + 1):
                sequence = legs[end - count : end]
                context = _weekly_context(weekly, sequence[0].high, last.low.date, settings, forming=False)
                if context is None:
                    continue
                sequence, failures = _evaluate_contractions(sequence, settings, mode, forming=False)
                if failures:
                    reasons.update(failures)
                    continue
                complete.append(_pattern(sequence, last.high, context, settings, method, sensitivity))

        if not legs or swings[-1].kind != "high" or swings[-1].date <= legs[-1].low.date:
            continue
        pending_high = swings[-1]
        pending_bars = bars.iloc[pending_high.index + 1 :]
        if pending_bars.empty:
            continue
        pending_low_date = pending_bars["low"].idxmin()
        pending_depth = 1 - float(pending_bars.loc[pending_low_date, "low"]) / pending_high.price
        pending_duration = int(bars.index.get_loc(pending_low_date)) - pending_high.index
        if not 0 < pending_depth < legs[-1].depth:
            continue
        for count in range(max(1, settings["min_contractions"] - 1), min(len(legs), settings["max_contractions"] - 1) + 1):
            sequence = legs[-count:]
            context = _weekly_context(weekly, sequence[0].high, pending_low_date, settings, forming=True)
            if context is None:
                continue
            sequence, failures = _evaluate_contractions(sequence, settings, mode, forming=True)
            if not failures:
                developing.append(
                    _pattern(
                        sequence, pending_high, context, settings, method, sensitivity, pending_depth, pending_duration
                    )
                )

    close = bars["close"]

    def priority(pattern: VCPPattern) -> tuple[float, pd.Timestamp, int]:
        age = len(bars) - 1 - pattern.contractions[-1].low.index
        current = float(close.iloc[-1])
        price_gap = abs(current / pattern.pivot - 1)
        confirmation = pattern.confirmed_at
        support_broken = (
            confirmation is not None
            and close.loc[confirmation :].min() < pattern.contractions[-1].low.price
        )
        too_late = confirmation is not None and confirmation >= close.index[-1] and current > pattern.pivot
        ranking = pattern.quality - 0.002 * age - 0.3 * min(price_gap, 0.4)
        ranking -= 0.5 * support_broken + 0.5 * too_late
        return ranking, pattern.pivot_date, -(confirmation or pattern.pivot_confirmed_at).value

    candidates = tuple(sorted(complete, key=priority, reverse=True))
    selected = candidates[0] if candidates else None
    if selected is not None:
        selected = replace(
            selected,
            rationale=(*selected.rationale, f"후보 {len(candidates)}개 중 수축 품질·최근성·Pivot 거리·지지선 유지로 선택"),
        )
    forming = max(developing, key=priority, default=None)
    reason = ("완료된 주봉과 사전 상승 추세를 충족하는 확정 수축을 찾지 못함",)
    return VCPResult(selected, forming, candidates, () if selected else tuple(sorted(reasons)) or reason)

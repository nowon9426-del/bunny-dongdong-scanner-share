"""Independent Minervini Original and Bunny Strict trend filters."""

from dataclasses import dataclass
from math import isfinite

import pandas as pd


STRICT = "strict"
ORIGINAL = "original"

_DEFAULT_ORIGINAL = {
    "min_high_ratio": 0.75,
    "min_low_multiple": 1.3,
    "sma200_months": 1,
    "min_rs": 70,
    "require_close_above_sma50": True,
    "require_close_above_sma150": True,
    "require_close_above_sma200": True,
    "require_sma50_above_sma150": True,
    "require_sma150_above_sma200": True,
}
_DEFAULT_STRICT = {
    **_DEFAULT_ORIGINAL,
    "min_low_multiple": 2.0,
    "sma200_months": 3,
    "recent_high_days": 126,
    "min_price": {"US": 30, "KR": 5_000},
    "min_turnover": {"US": 1_000_000, "KR": 1_000_000_000},
}

_REASONS = {
    "close_above_sma50": "종가가 SMA50 이하",
    "close_above_sma150": "종가가 SMA150 이하",
    "close_above_sma200": "종가가 SMA200 이하",
    "sma50_above_sma150": "SMA50이 SMA150 이하",
    "sma150_above_sma200": "SMA150이 SMA200 이하",
    "sma200_rising": "SMA200 상승 기간 부족",
    "near_52w_high": "52주 최고가 대비 주가 기준 미달",
    "above_52w_low": "52주 최저가 대비 주가 기준 미달",
    "rs_minimum": "국가별 RS 백분위 기준 미달 또는 산출 불가",
    "recent_high": "설정한 기간 내 52주 신고가가 확인되지 않음",
    "min_price": "거래 통화 기준 최소 주가 미달",
    "min_turnover": "평균 일거래대금 기준 미달 또는 거래대금 누락",
    "history": "Trend Template 산출에 필요한 가격 이력 부족",
}


@dataclass(frozen=True)
class TrendResult:
    passed: bool
    checks: dict[str, bool]
    reasons: tuple[str, ...]
    metrics: dict[str, float | bool | None]


def strategy_mode(mode: str) -> str:
    value = mode.strip().lower().replace(" ", "_")
    if value in {"strict", "bunny_strict", "b", "mode_b"}:
        return STRICT
    if value in {"original", "minervini_original", "a", "mode_a"}:
        return ORIGINAL
    raise ValueError(f"Unknown strategy mode: {mode}")


def trend_settings(cfg: dict, mode: str) -> dict:
    selected_mode = strategy_mode(mode)
    defaults = _DEFAULT_STRICT if selected_mode == STRICT else _DEFAULT_ORIGINAL
    overrides = cfg.get("trend", {}).get(selected_mode, {})
    settings = {**defaults, **overrides}
    for key in ("min_price", "min_turnover"):
        if key in settings:
            settings[key] = {**defaults.get(key, {}), **overrides.get(key, {})}
    return settings


def prepare_trend(bars: pd.DataFrame, cfg: dict, mode: str) -> pd.DataFrame:
    settings = trend_settings(cfg, mode)
    shared = cfg.get("trend", {})
    month_sessions = shared.get("sma_month_sessions", 21)
    year_sessions = shared.get("year_sessions", 252)
    turnover_days = shared.get("turnover_days", 20)
    close = bars["close"]
    raw_close = bars["raw_close"].where(bars["raw_close"].notna(), close) if "raw_close" in bars else close
    raw_volume = bars["raw_volume"] if "raw_volume" in bars else bars["volume"]
    traded_value = raw_close * raw_volume
    if "turnover" in bars:
        traded_value = bars["turnover"].combine_first(traded_value)
    result = pd.DataFrame(
        {
            "close": close,
            "raw_close": raw_close,
            "sma50": close.rolling(50).mean(),
            "sma150": close.rolling(150).mean(),
            "sma200": close.rolling(200).mean(),
            "high_52w": bars["high"].rolling(year_sessions).max(),
            "low_52w": bars["low"].rolling(year_sessions).min(),
            "turnover": traded_value.rolling(turnover_days).mean(),
        }
    )
    sma200 = result["sma200"]
    rising = pd.Series(True, index=bars.index)
    for month in range(settings["sma200_months"]):
        rising &= sma200.shift(month * month_sessions) > sma200.shift((month + 1) * month_sessions)
    result["sma200_rising"] = rising
    recent_high_days = settings.get("recent_high_days", 0)
    if recent_high_days:
        made_new_high = bars["high"].gt(result["high_52w"].shift())
        result["recent_high"] = made_new_high.rolling(recent_high_days, min_periods=1).max().astype(bool)
    else:
        result["recent_high"] = False
    return result


def evaluate_trend(
    bars: pd.DataFrame,
    rs_percentile: float | None,
    country: str,
    cfg: dict,
    mode: str = STRICT,
    *,
    prepared: pd.DataFrame | None = None,
) -> TrendResult:
    settings = trend_settings(cfg, mode)
    history = prepare_trend(bars, cfg, mode) if prepared is None else prepared
    if history.empty:
        return TrendResult(False, {"history": False}, (_REASONS["history"],), {})
    row = history.iloc[-1]
    close = row["close"]
    sma50 = row["sma50"]
    sma150 = row["sma150"]
    sma200 = row["sma200"]
    comparisons = {
        "close_above_sma50": close > sma50,
        "close_above_sma150": close > sma150,
        "close_above_sma200": close > sma200,
        "sma50_above_sma150": sma50 > sma150,
        "sma150_above_sma200": sma150 > sma200,
    }
    checks = {
        key: bool(result)
        for key, result in comparisons.items()
        if settings[f"require_{key}"]
    }
    minimum_price = settings.get("min_price", {}).get(country.upper(), 0)
    minimum_turnover = settings.get("min_turnover", {}).get(country.upper(), 0)
    if settings["sma200_months"]:
        checks["sma200_rising"] = bool(row["sma200_rising"])
    if settings["min_high_ratio"]:
        checks["near_52w_high"] = bool(close >= row["high_52w"] * settings["min_high_ratio"])
    if settings["min_low_multiple"]:
        checks["above_52w_low"] = bool(close >= row["low_52w"] * settings["min_low_multiple"])
    if settings["min_rs"]:
        checks["rs_minimum"] = rs_percentile is not None and bool(rs_percentile >= settings["min_rs"])
    if settings.get("recent_high_days"):
        checks["recent_high"] = bool(row["recent_high"])
    if minimum_price:
        checks["min_price"] = bool(row["raw_close"] >= minimum_price)
    if minimum_turnover:
        checks["min_turnover"] = bool(row["turnover"] >= minimum_turnover)
    checks["history"] = bool(isfinite(close) and close > 0)
    metrics = {
        key: bool(value) if key in {"sma200_rising", "recent_high"} else _finite_number(value)
        for key, value in row.items()
    }
    metrics["rs_percentile"] = _finite_number(rs_percentile)
    return TrendResult(all(checks.values()), checks, tuple(_REASONS[key] for key in checks if not checks[key]), metrics)


def _finite_number(value: float | None) -> float | None:
    return float(value) if value is not None and isfinite(value) else None

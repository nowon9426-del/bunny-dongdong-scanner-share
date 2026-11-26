"""Load default configuration and a project-local user override."""

from copy import deepcopy
from math import isfinite
from pathlib import Path
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"
LOCAL_CONFIG = ROOT / "config.local.yaml"


def _merge(defaults, updates, path=""):
    if not isinstance(updates, dict):
        raise ValueError(f"{path or 'config'}는 YAML 매핑이어야 합니다.")
    config = deepcopy(defaults)
    for key, value in updates.items():
        label = f"{path}.{key}" if path else key
        if key not in defaults:
            raise ValueError(f"알 수 없는 설정: {label}")
        original = defaults[key]
        if isinstance(original, dict):
            config[key] = _merge(original, value, label)
            continue
        valid = type(value) is type(original)
        if type(original) is float:
            valid = type(value) in {int, float} and isfinite(value)
        if isinstance(original, list):
            accepted = {type(item) for item in original}
            if float in accepted:
                accepted.add(int)
            valid = isinstance(value, list) and all(
                type(item) in accepted and (type(item) is not float or isfinite(item)) for item in value
            )
        if not valid:
            raise ValueError(f"설정 값 형식 오류: {label}")
        config[key] = value
    return config


def _read(path):
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {} if raw is None else raw


def validate_config(updates):
    cfg = _merge(_read(DEFAULT_CONFIG), updates)
    if cfg["mode"] not in {"strict", "original"}:
        raise ValueError("mode는 strict 또는 original이어야 합니다.")
    if cfg["schedule"]["weekday_mode"] not in {"full", "watchlist"}:
        raise ValueError("schedule.weekday_mode는 full 또는 watchlist이어야 합니다.")
    vcp, pivot, volume, risk = (cfg[key] for key in ("vcp", "pivot", "volume", "risk"))
    if not 2 <= vcp["min_contractions"] <= vcp["ideal_contractions"] <= vcp["max_contractions"] <= 6:
        raise ValueError("수축 횟수는 2~6 범위에서 최소, 이상, 최대 순서로 설정하세요.")
    if not 4 <= vcp["min_weeks"] <= vcp["preferred_weeks"] <= vcp["max_weeks"] <= 26:
        raise ValueError("베이스 길이는 4~26주 범위에서 최소, 우선, 최대 순서로 설정하세요.")
    if not 0 < pivot["ready_distance"] <= pivot["watch_distance"] < 1:
        raise ValueError("READY와 WATCH 범위를 확인하세요.")
    if not 0 < pivot["extended_distance"] <= 0.05 or not all(
        0 <= pivot[key] <= pivot["extended_distance"] for key in ("strict_buy_zone", "original_buy_zone")
    ):
        raise ValueError("매수 구간은 추격 기준 이내이며 추격 기준은 최대 5%입니다.")
    if not 0 < risk["max_loss"] <= 0.10 or not 0 < risk["account_risk_rate"] <= 1:
        raise ValueError("최대 계획 손실률은 0% 초과 10% 이하이어야 합니다.")
    if not 0 < volume["dryup_short"] <= volume["dryup_long"] or not (
        0 < volume["dryup_strong"] <= volume["dryup_good"] <= volume["dryup_normal"]
    ) or not (0 < volume["breakout_weak"] <= volume["breakout_confirm"] <= volume["breakout_strong"]):
        raise ValueError("거래량 기간과 임계값의 순서를 확인하세요.")
    if cfg["data"]["history_years"] < 3:
        raise ValueError("일봉 수집 기간은 최소 3년입니다.")
    for section, keys in {
        "data": ("request_timeout", "workers", "batch_size"),
        "trend": ("sma_month_sessions", "year_sessions", "turnover_days"),
        "volume": ("breakout_lookback",),
        "risk": ("atr_multiple", "atr_period"),
        "watchlist": ("review_weeks",),
        "market": ("outcome_sessions", "outcome_lookback_days"),
        "portfolio": ("tennis_max_pullback_sessions", "tennis_max_recovery_sessions"),
        "backtest": ("max_holding_sessions", "max_positions", "warmup_sessions"),
    }.items():
        if any(cfg[section][key] <= 0 for key in keys):
            raise ValueError(f"{section}의 기간, 반복 수와 배수는 양수이어야 합니다.")
    if not 0 <= cfg["market"]["bearish_breadth"] <= cfg["market"]["bullish_breadth"] <= 1:
        raise ValueError("시장 참여율 임계값은 0~1 사이에서 약세, 강세 순서로 설정하세요.")
    if not all(0 <= cfg["trend"][mode]["min_rs"] <= 100 for mode in ("original", "strict")):
        raise ValueError("RS 임계값은 0~100 범위입니다.")
    if not 0 <= cfg["score"]["min_watchlist"] <= 100:
        raise ValueError("관심종목 점수 기준은 0~100 범위입니다.")
    if cfg["schedule"]["data_delay_minutes"] < 0 or cfg["output"]["chart_limit"] < 0:
        raise ValueError("마감 지연과 차트 저장 수는 0 이상이어야 합니다.")
    if not all(cfg["risk"]["account_equity"][country] > 0 for country in ("US", "KR")):
        raise ValueError("계좌 자산은 양수이어야 합니다.")
    if any(item <= 0 for field in ("zigzag_thresholds", "atr_multiples", "peak_radii") for item in vcp[field]):
        raise ValueError("Swing 민감도는 양수이어야 합니다.")
    if not any(vcp[field] for field in ("zigzag_thresholds", "atr_multiples", "peak_radii")):
        raise ValueError("Swing 검출 방법을 하나 이상 설정하세요.")
    return cfg


def load_config(path=None):
    path = Path(path) if path else LOCAL_CONFIG
    return validate_config(_read(path) if path.exists() else {})


def save_config(yaml_text, path=LOCAL_CONFIG):
    raw = yaml.safe_load(yaml_text)
    validated = validate_config({} if raw is None else raw)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(yaml.safe_dump(validated, allow_unicode=True, sort_keys=False), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return validated

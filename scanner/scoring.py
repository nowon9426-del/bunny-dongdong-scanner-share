"""Auditable 100-point ranking of trend, contraction, volume, and trade setup."""

from dataclasses import dataclass
from math import isfinite

from .pivot_detector import PivotResult
from .risk_manager import RiskResult
from .trend_template import TrendResult
from .vcp_detector import VCPResult
from .volume_analysis import VolumeResult, volume_settings


COMPONENT_MAXIMA = {
    "trend": 20,
    "vcp": 25,
    "volume": 20,
    "rs": 10,
    "pivot": 10,
    "time": 5,
    "risk": 10,
}


@dataclass(frozen=True)
class ScoreResult:
    total: float
    grade: str
    components: dict[str, float]
    reasons: dict[str, str]


def _fraction(value: float) -> float:
    return min(1, max(0, value))


def _grade(value: float) -> str:
    return next(letter for cutoff, letter in ((90, "S"), (80, "A"), (70, "B"), (60, "C"), (0, "F")) if value >= cutoff)


def score_candidate(
    trend: TrendResult,
    vcp: VCPResult,
    volume: VolumeResult,
    pivot: PivotResult,
    risk: RiskResult,
    rs_percentile: float | None,
    cfg: dict,
) -> ScoreResult:
    points = {}
    notes = {}

    real_checks = {name: passed for name, passed in trend.checks.items() if name != "history"}
    passed_count = sum(real_checks.values())
    pass_rate = passed_count / len(real_checks) if real_checks else float(trend.passed)
    sma50, sma200 = trend.metrics.get("sma50"), trend.metrics.get("sma200")
    ma_margin = _fraction((sma50 / sma200 - 1) / 0.15) if sma50 and sma200 else 0
    points["trend"] = 16 * pass_rate + 4 * ma_margin
    notes["trend"] = f"필터 통과 {passed_count}/{len(real_checks)}, SMA50과 SMA200 간격 반영"
    if trend.reasons:
        notes["trend"] += " / " + " / ".join(trend.reasons)

    pattern = vcp.pattern or vcp.forming
    if pattern is None:
        points["vcp"] = 0
        notes["vcp"] = " / ".join(vcp.reasons) or "확인된 VCP 없음"
    else:
        credit = 0.55 if pattern.forming else 1
        points["vcp"] = 25 * pattern.quality * credit
        notes["vcp"] = " / ".join(pattern.rationale)
        if pattern.forming:
            notes["vcp"] += " / 마지막 수축 미확정 감점"

    settings = volume_settings(cfg)
    dryup = volume.dryup_ratio
    if dryup is None or dryup > settings["dryup_normal"]:
        dryup_points = 0
    elif dryup <= settings["dryup_strong"]:
        dryup_points = 12
    elif dryup <= settings["dryup_good"]:
        dryup_points = 9
    else:
        dryup_points = 5
    ratio_points = 5 * _fraction((volume.up_down_ratio - 1) / 0.75) if volume.up_down_ratio is not None else 0
    comparisons = tuple(zip(volume.contraction_averages, volume.contraction_averages[1:]))
    volume_downs = sum(a is not None and b is not None and b < a for a, b in comparisons)
    contraction_points = 3 * volume_downs / len(comparisons) if comparisons else 0
    points["volume"] = dryup_points + ratio_points + contraction_points
    dryup_text = f"{dryup:.2f}" if dryup is not None else "산출 불가"
    up_down_text = f"{volume.up_down_ratio:.2f}" if volume.up_down_ratio is not None else "산출 불가"
    notes["volume"] = (
        f"Dry-up {dryup_text} ({volume.dryup_rating}) / 상승·하락 거래량비 {up_down_text} "
        f"/ 수축 간 거래량 감소 {volume_downs}/{len(comparisons)}"
    )

    has_rs = rs_percentile is not None and isfinite(rs_percentile)
    points["rs"] = 10 * _fraction(rs_percentile / 100) if has_rs else 0
    notes["rs"] = f"자체 RS 백분위 {rs_percentile:.1f}" if has_rs else "RS 산출 불가"

    distance = pivot.distance
    if distance is None or pivot.status in {"EXTENDED", "FAILED", "INVALIDATED"}:
        points["pivot"] = 0
    elif distance <= 0:
        watch_distance = cfg.get("pivot", {}).get("watch_distance", 0.10)
        points["pivot"] = 10 * _fraction(1 + distance / watch_distance) if watch_distance else 0
    else:
        points["pivot"] = 8.5 if pivot.in_buy_zone else 2
    distance_text = f"{distance:+.2%}" if distance is not None else "산출 불가"
    notes["pivot"] = f"Pivot 거리 {distance_text} / {pivot.reason}"

    durations = () if pattern is None else tuple(leg.duration for leg in pattern.contractions)
    reductions = sum(b < a for a, b in zip(durations, durations[1:]))
    points["time"] = 5 * reductions / (len(durations) - 1) if len(durations) > 1 else 0
    notes["time"] = f"직전 수축보다 기간이 줄어든 횟수 {reductions}/{max(0, len(durations) - 1)}"

    if not risk.eligible or risk.loss_rate is None:
        points["risk"] = 0
    else:
        max_loss = cfg.get("risk", {}).get("max_loss", 0.10)
        risk_usage = max(risk.loss_rate, risk.structure_risk or 0) / max_loss
        points["risk"] = 10 * _fraction(1.35 - risk_usage)
    loss_text = f"{risk.loss_rate:.2%}" if risk.loss_rate is not None else "산출 불가"
    notes["risk"] = f"계획 손실률 {loss_text} / {risk.reason}"

    components = {name: round(min(COMPONENT_MAXIMA[name], value), 2) for name, value in points.items()}
    total = round(sum(components.values()), 2)
    return ScoreResult(total, _grade(total), components, notes)

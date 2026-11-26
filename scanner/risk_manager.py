"""ATR and structure-based risk estimates in the asset's trading currency."""

from dataclasses import dataclass
from math import floor, isfinite


_DEFAULTS = {
    "atr_period": 20,
    "atr_multiple": 2.0,
    "max_loss": 0.10,
    "account_risk_rate": 0.005,
    "structure_buffer": 0.002,
}


@dataclass(frozen=True)
class RiskResult:
    entry: float | None
    atr: float | None
    atr_stop: float | None
    max_loss_stop: float | None
    structure_stop: float | None
    stop: float | None
    loss_rate: float | None
    target_1r: float | None
    target_2r: float | None
    target_3r: float | None
    account_risk: float | None
    quantity: int
    structure_risk: float | None
    eligible: bool
    reason: str


def calculate_risk(
    entry: float | None, atr: float | None, structure_low: float | None, equity: float, cfg: dict
) -> RiskResult:
    settings = {**_DEFAULTS, **cfg.get("risk", {})}
    if not 0 < settings["max_loss"] <= 0.10:
        raise ValueError("Maximum planned loss must be positive and no greater than 10%.")
    if not 0 <= settings["account_risk_rate"] <= 1:
        raise ValueError("Account risk rate must be from 0 to 100%.")
    if settings["atr_multiple"] <= 0 or not 0 < settings["structure_buffer"] < 1:
        raise ValueError("ATR multiplier and structure buffer must be positive.")
    account_risk = equity * settings["account_risk_rate"] if isfinite(equity) and equity >= 0 else None
    valid_entry = entry is not None and isfinite(entry) and entry > 0
    valid_atr = atr is not None and isfinite(atr) and atr > 0
    if not valid_entry or not valid_atr:
        return RiskResult(
            entry if valid_entry else None, atr if valid_atr else None,
            None, None, None, None, None, None, None, None, account_risk, 0, None,
            False, "유효한 예상 진입가와 ATR이 필요함",
        )
    atr_stop = entry - settings["atr_multiple"] * atr
    max_loss_stop = entry * (1 - settings["max_loss"])
    stop = max(atr_stop, max_loss_stop)
    per_share = entry - stop
    valid_structure = structure_low is not None and isfinite(structure_low) and 0 < structure_low < entry
    structure_stop = structure_low * (1 - settings["structure_buffer"]) if valid_structure else None
    structure_risk = (entry - structure_stop) / entry if structure_stop is not None else None
    eligible = account_risk is not None and per_share > 0
    reason = "설정한 계획 손실 한도 이내"
    if structure_low is not None and not valid_structure:
        eligible, reason = False, "마지막 수축 저점이 예상 진입가 아래의 유효 가격이 아님"
    elif structure_risk is not None and structure_risk > settings["max_loss"] + 1e-12:
        eligible, reason = False, "구조적 손절에 필요한 위험이 계획 손실 한도 초과"
    elif not eligible:
        reason = "계좌 자산 또는 주당 계획 위험을 산출할 수 없음"
    quantity = floor(account_risk / per_share) if eligible else 0
    return RiskResult(
        entry, atr, atr_stop, max_loss_stop, structure_stop, stop, per_share / entry,
        entry + per_share, entry + 2 * per_share, entry + 3 * per_share,
        account_risk, quantity, structure_risk, eligible, reason,
    )

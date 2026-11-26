"""Track manually recorded transactions and post-entry price action."""

from datetime import date
from math import isfinite

import numpy as np
import pandas as pd


def add_position(db, symbol, entry_date, price, shares, stop, pivot=None, setup_id=None):
    entry_date = date.fromisoformat(str(entry_date)).isoformat()
    if (
        not all(isfinite(value) for value in (price, stop, shares))
        or not 0 < stop < price
        or shares < 1
        or shares != int(shares)
    ):
        raise ValueError("수량은 양수이며 손절가는 매수가보다 낮아야 합니다.")
    if (price - stop) / price > 0.10000001:
        raise ValueError("최초 계획 손실률은 10% 이내로 입력하세요.")
    with db.connect() as conn:
        result = conn.execute(
            """INSERT INTO positions (symbol,ticker,name,country,exchange,entry_date,entry,shares,stop,pivot,setup_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (symbol.key, symbol.ticker, symbol.name, symbol.country, symbol.exchange,
             entry_date, price, int(shares), stop, pivot, setup_id),
        )
        return result.lastrowid


def close_position(db, position_id, exit_date, price):
    exit_date = date.fromisoformat(str(exit_date)).isoformat()
    if not isfinite(price) or price <= 0:
        raise ValueError("청산가는 양수이어야 합니다.")
    with db.connect() as conn:
        result = conn.execute(
            """UPDATE positions SET exit_date=?,exit_price=?
               WHERE id=? AND exit_date IS NULL AND entry_date<=?""",
            (exit_date, price, position_id, exit_date),
        )
        if result.rowcount != 1:
            raise ValueError("열린 포지션과 청산 날짜를 확인하세요.")


def read_positions(db, open_only=False):
    query = "SELECT * FROM positions"
    if open_only:
        query += " WHERE exit_date IS NULL"
    with db.connect() as conn:
        return [dict(row) for row in conn.execute(query + " ORDER BY entry_date DESC, id DESC")]


def tennis_ball(bars, config):
    settings = config["portfolio"]
    max_pullback = settings["tennis_max_pullback_sessions"]
    max_recovery = settings["tennis_max_recovery_sessions"]
    bars = bars.iloc[-(max_pullback + max_recovery + 8):]
    close = bars["close"].to_numpy()
    volume = bars["volume"].to_numpy()
    latest = None
    shallow = False
    for peak in range(len(bars) - 1):
        if peak > 0 and close[peak] < close[peak - 1]:
            continue
        for trough in range(peak + 1, min(peak + max_pullback + 1, len(bars))):
            if close[peak] != max(close[peak:trough + 1]) or close[trough] != min(close[peak:trough + 1]):
                continue
            drop = close[peak] - close[trough]
            if not 0 < drop / close[peak] <= settings["tennis_max_depth"]:
                continue
            shallow |= trough >= len(bars) - max_recovery - 1
            for recover in range(trough + 1, min(trough + max_recovery + 1, len(bars))):
                if min(close[trough:recover + 1]) < close[trough]:
                    break
                ratio = (close[recover] - close[trough]) / drop
                if ratio >= settings["tennis_min_recovery"] and (
                    volume[trough + 1:recover + 1].mean() > volume[peak + 1:trough + 1].mean()
                ):
                    if latest is None or bars.index[recover] > latest["recovery_date"]:
                        latest = {
                            "peak_date": bars.index[peak], "trough_date": bars.index[trough],
                            "recovery_date": bars.index[recover], "depth": float(drop / close[peak]),
                            "recovery": float(ratio), "pullback_days": trough - peak,
                            "recovery_days": recover - trough,
                        }
                    break
    return shallow, latest


def monitor_position(position, frame, config, candidate=None):
    entry_date = pd.Timestamp(position["entry_date"])
    exit_date = pd.Timestamp(position["exit_date"]) if position.get("exit_date") else None
    bars = frame.loc[entry_date:exit_date].copy()
    if bars.empty or bars.index[0] != entry_date:
        return {"warning": "매수일의 일봉을 찾을 수 없습니다."}
    if exit_date is not None and bars.index[-1] != exit_date:
        return {"warning": "청산일의 일봉을 찾을 수 없어 기업행동 반영 손익을 계산하지 못했습니다."}
    price_fields = ["close", "high", "low"]
    raw_fields = [f"raw_{field}" for field in price_fields]
    if not all(field in bars for field in raw_fields) or bars[raw_fields].isna().any().any():
        return {"warning": "원가격이나 기업행동 데이터가 부족해 실제 체결가 기준 손익 계산을 보류합니다."}
    factors = bars.get("split_ratio", pd.Series(1.0, index=bars.index)).fillna(1.0).replace(0, 1.0)
    factors = factors.copy()
    factors.iloc[0] = 1.0
    factors = factors.cumprod()
    for field in price_fields:
        bars[field] = bars[f"raw_{field}"] * factors
    entry = position["entry"]
    # Daily extremes can precede the entry or follow the exit when only dates are known.
    observed = bars.iloc[1:-1] if exit_date is not None else bars.iloc[1:]
    stop_crossings = observed.index[observed["low"] <= position["stop"]]
    stop_date = stop_crossings[0].date().isoformat() if len(stop_crossings) else None
    changes = bars["close"].diff().loc[observed.index]
    up, down = int((changes > 0).sum()), int((changes < 0).sum())
    up_volume = observed.loc[changes > 0, "volume"].mean()
    down_volume = observed.loc[changes < 0, "volume"].mean()
    shallow, tennis = tennis_ball(observed, config)
    last_close = float(bars["close"].iloc[-1])
    exit_price = position.get("exit_price")
    if exit_price is not None:
        last_close = float(exit_price * factors.iloc[-1])
        if stop_date is None and last_close <= position["stop"]:
            stop_date = bars.index[-1].date().isoformat()
    known_highs = [entry, float(observed["high"].max())] if not observed.empty else [entry]
    known_lows = [entry, float(observed["low"].min())] if not observed.empty else [entry]
    if exit_price is not None:
        known_highs.append(last_close)
        known_lows.append(last_close)
    pivot = position.get("pivot")
    support_failure = bool(pivot and not observed.empty and (observed["close"] < pivot).any())
    add_allowed = bool(
        candidate and candidate.get("symbol") == position["symbol"]
        and candidate.get("actionable") and candidate.get("status") == "CONFIRMED"
        and candidate.get("session") == bars.index[-1].date().isoformat()
        and candidate.get("setup_id") and candidate["setup_id"] != position.get("setup_id")
        and candidate.get("pivot_date") and candidate["pivot_date"] > position["entry_date"]
        and last_close > entry and exit_price is None and stop_date is None
    )
    return {
        "return": last_close / entry - 1,
        "mfe": max(known_highs) / entry - 1,
        "mae": min(known_lows) / entry - 1,
        "up_days": up, "down_days": down, "up_down_days": up / down if down else None,
        "up_down_volume": float(up_volume / down_volume) if down_volume > 0 and np.isfinite(up_volume) else None,
        "follow_through": bool(not observed.empty and (observed["close"] > entry * 1.02).any()),
        "shallow_pullback": shallow, "tennis_ball": tennis,
        "pivot_supported": bool(pivot and last_close >= pivot),
        "breakout_failed": support_failure, "stop_hit": stop_date is not None,
        "stop_hit_date": stop_date,
        "add_allowed": add_allowed,
        "as_of": bars.index[-1].date().isoformat(),
    }

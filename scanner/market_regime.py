"""Market regime from index trends and exchange-universe participation."""

from dataclasses import dataclass


BENCHMARKS = {"US": ("^GSPC", "^IXIC"), "KR": ("^KS11", "^KQ11")}


@dataclass
class MarketResult:
    country: str
    regime: str
    indices: dict
    breadth: float | None
    universe_count: int
    above_sma50: int
    new_highs: int
    new_lows: int
    breakout_success: int
    breakout_failure: int
    breakout_pending: int
    breakout_success_rate: float | None
    breakout_failure_rate: float | None
    breadth_session: str | None = None


def classify_regime(trend_votes, breadth, config):
    if trend_votes is None or breadth is None:
        return "UNKNOWN"
    market = config.get("market", {})
    if trend_votes > 0.5 and breadth >= market.get("bullish_breadth", 0.60):
        return "BULLISH"
    if trend_votes < 0.5 and breadth <= market.get("bearish_breadth", 0.40):
        return "BEARISH"
    return "NEUTRAL"


def evaluate_market(country, stock_frames, benchmark_frames, config, breakout_counts=None, *,
                    breadth_reference=None, breadth_session=None):
    indices = {}
    votes = []
    for symbol in BENCHMARKS[country]:
        bars = benchmark_frames.get(symbol)
        if bars is None or len(bars) < 200:
            continue
        close = bars["close"]
        sma50 = float(close.iloc[-50:].mean())
        sma200 = float(close.iloc[-200:].mean())
        rising = bool(sma50 > close.iloc[-71:-21].mean())
        indices[symbol] = {
            "session": bars.index[-1].date().isoformat(), "close": float(close.iloc[-1]),
            "sma50": sma50, "sma200": sma200, "rising_sma50": rising,
        }
        votes.append(bool(close.iloc[-1] > sma50 > sma200 and rising))
    if breadth_reference is None:
        total = above = highs = lows = 0
        year = config["trend"]["year_sessions"]
        for bars in stock_frames.values():
            if len(bars) < 50:
                continue
            total += 1
            above += int(bars["close"].iloc[-1] > bars["close"].iloc[-50:].mean())
            if len(bars) > year:
                previous = bars.iloc[-year - 1:-1]
                highs += int(bars["high"].iloc[-1] >= previous["high"].max())
                lows += int(bars["low"].iloc[-1] <= previous["low"].min())
    else:
        total, above, highs, lows = (breadth_reference[key] for key in (
            "universe_count", "above_sma50", "new_highs", "new_lows",
        ))
    breadth = above / total if total else None
    counts = breakout_counts or {}
    success, failed, pending = (counts.get(key, 0) for key in ("SUCCESS", "FAILED", "PENDING"))
    mature = success + failed
    return MarketResult(
        country, classify_regime(sum(votes) / len(votes) if votes else None, breadth, config),
        indices, breadth, total, above, highs, lows, success, failed, pending,
        success / mature if mature else None, failed / mature if mature else None,
        breadth_session,
    )

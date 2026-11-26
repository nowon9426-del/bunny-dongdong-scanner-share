"""Replay completed daily bars and simulate next-session fills in local currency."""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Mapping
import math

import numpy as np
import pandas as pd

from .calendar import completed_weekly, sessions as exchange_sessions
from .indicators import wilder_atr
from .market_regime import BENCHMARKS, classify_regime
from .pivot_detector import evaluate_pivot
from .relative_strength import percentile_rank, rs_raw_series
from .risk_manager import calculate_risk
from .scoring import score_candidate
from .trend_template import evaluate_trend, prepare_trend, trend_settings
from .vcp_detector import detect_vcp
from .volume_analysis import analyze_volume, breakout_volume_series, volume_settings


VARIANTS = {
    "A": "Trend Template",
    "B": "Trend Template + VCP",
    "C": "Trend Template + VCP + 거래량",
    "D": "BUNNY STRICT",
    "E": "BUNNY STRICT + 시장 환경",
}
EXIT_STRATEGIES = ("2R", "3R", "PARTIAL_TRAIL", "TIME")
FORWARD_SESSIONS = (5, 10, 20, 40)
TRADE_COLUMNS = [
    "symbol", "signal_date", "entry_date", "exit_date", "signal_score", "regime",
    "entry_price", "exit_price", "initial_shares", "capital_used", "fees", "pnl",
    "return", "holding_sessions", "exit_reason", "partial_exit_date",
    "partial_exit_price", "breakout_failed", *[f"forward_{n}" for n in FORWARD_SESSIONS],
]


@dataclass(frozen=True)
class BacktestResult:
    variant: str
    country: str
    exit_strategy: str
    trades: pd.DataFrame
    equity: pd.DataFrame
    metrics: dict
    coverage: dict
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class WalkForwardResult:
    selected_case: str
    development: pd.DataFrame
    holdout: BacktestResult


@dataclass(frozen=True)
class EntrySignal:
    date: pd.Timestamp
    level: float
    ceiling: float
    atr: float
    support: float | None = None
    score: float | None = None
    regime: str = "UNKNOWN"


@dataclass
class Position:
    signal: EntrySignal
    entry_date: pd.Timestamp
    entry_session: int
    entry_price: float
    initial_shares: int
    shares: float
    cost: float
    fees: float
    entry_basis: float
    stop: float
    target: float
    last_close: float
    price_factor: float
    proceeds: float = 0.0
    partial_date: pd.Timestamp | None = None
    partial_price: float | None = None
    peak: float = 0.0


@dataclass(frozen=True)
class FillCosts:
    commission: float
    tax: float
    slippage: float


@dataclass
class ReplaySymbol:
    bars: pd.DataFrame
    trend: pd.DataFrame
    atr: pd.Series
    weekly: pd.DataFrame = field(default_factory=pd.DataFrame)
    volume_ratios: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    min_rank: float = 70
    trend_passed: bool = False
    seen_setups: set = field(default_factory=set)


def _setting(section: Mapping, name: str, country: str, default):
    value = section.get(name, default)
    return value.get(country, default) if isinstance(value, Mapping) else value


def _merge(base: Mapping, override: Mapping) -> dict:
    updated = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(updated.get(key), Mapping):
            updated[key] = _merge(updated[key], value)
        else:
            updated[key] = value
    return updated


def _history_subset(histories, universe, country):
    if universe is None:
        return {key: bars for key, bars in histories.items() if not bars.empty}
    keys = {symbol.key for symbol in universe if symbol.country == country}
    return {key: bars for key, bars in histories.items() if key in keys and not bars.empty}


def _price_factor(bar: pd.Series) -> float:
    factor = float(bar.get("split_factor", 0) or 0)
    if not np.isfinite(factor) or factor <= 0:
        factor = float(bar.get("raw_close", bar["close"]) / bar["close"])
    return factor if np.isfinite(factor) and factor > 0 else 1.0


def _raw_price(bar: pd.Series, column: str, factor: float) -> float:
    value = float(bar.get(f"raw_{column}", float("nan")))
    return value if np.isfinite(value) and value > 0 else float(bar[column]) * factor


def _ranks(histories):
    raw = pd.DataFrame({key: rs_raw_series(bars["close"]) for key, bars in histories.items()})
    return percentile_rank(raw) if not raw.empty else raw


def _market_series(histories, benchmark_histories, sessions, config, max_lag):
    breadth = pd.DataFrame({
        key: (bars["close"] > bars["close"].rolling(50).mean()).where(bars["close"].rolling(50).count() >= 50)
        for key, bars in histories.items()
    }).mean(axis=1)
    votes = {}
    for key, bars in benchmark_histories.items():
        close = bars["close"]
        ma50, ma200 = close.rolling(50).mean(), close.rolling(200).mean()
        vote = ((close > ma50) & (ma50 > ma200) & (ma50 > ma50.shift(21))).where(ma200.notna())
        aligned = vote.reindex(sessions)
        votes[key] = aligned.ffill(limit=max_lag) if max_lag else aligned
    mean_vote = pd.DataFrame(votes, index=sessions).mean(axis=1)
    return pd.Series({
        day: classify_regime(
            float(mean_vote.at[day]) if pd.notna(mean_vote.at[day]) else None,
            float(breadth[day]) if day in breadth.index and pd.notna(breadth[day]) else None,
            config,
        )
        for day in sessions
    }, dtype="object")


def _prepare_replay(histories, country, config, mode, variant):
    period = int(config.get("risk", {}).get("atr_period", 20))
    min_rank = trend_settings(config, mode)["min_rs"]
    return {
        key: ReplaySymbol(
            bars, prepare_trend(bars, config, mode), wilder_atr(bars, period),
            completed_weekly(bars, country) if variant != "A" else pd.DataFrame(),
            breakout_volume_series(bars, config) if variant in {"C", "D", "E"} else pd.Series(dtype=float),
            min_rank,
        )
        for key, bars in histories.items()
    }


def _signal_for_day(replay, location, day, country, variant, mode, rank, regime, config):
    if not pd.notna(rank) or rank < replay.min_rank:
        replay.trend_passed = False
        return None
    prefix = replay.bars.iloc[:location + 1]
    atr = float(replay.atr.iloc[location])
    if not np.isfinite(atr) or atr <= 0 or prefix["volume"].iloc[-1] <= 0:
        return None
    trend = evaluate_trend(prefix, float(rank), country, config, mode, prepared=replay.trend.iloc[location:location + 1])
    previously_passed = replay.trend_passed
    replay.trend_passed = trend.passed
    if not trend.passed:
        return None
    if variant == "E" and regime not in {"BULLISH", "NEUTRAL"}:
        return None
    if variant == "A":
        if previously_passed:
            return None
        price = float(prefix["close"].iloc[-1])
        spread = float(config.get("pivot", {}).get("original_buy_zone", .05))
        return EntrySignal(day, price, price * (1 + spread), atr, regime=regime)

    if variant != "B" and not replay.volume_ratios.iloc[location] >= volume_settings(config)["breakout_confirm"]:
        return None
    previous, current = prefix["close"].iloc[-2:]
    if current <= previous:
        return None
    vcp_settings = config.get("vcp", {})
    search_bars = 7 * vcp_settings.get("max_weeks", 26) + vcp_settings.get("max_pivot_age_sessions", 55) + 40
    possible = prefix["high"].iloc[-search_bars:-1].to_numpy()
    if not np.any((possible >= previous) & (possible < current)):
        return None
    weekly = replay.weekly.loc[:day]
    vcp = detect_vcp(prefix, weekly, config, mode)
    if vcp.pattern is None:
        return None
    volume = analyze_volume(prefix, vcp.pattern, config, weekly=weekly)
    pivot = evaluate_pivot(prefix, vcp, volume, config, mode, trend_passed=True)
    accepted_status = {"CONFIRMED", "TRIGGERED"} if variant == "B" else {"CONFIRMED"}
    if pivot.status not in accepted_status or pivot.breakout_date != day or not pivot.in_buy_zone or pivot.pivot is None:
        return None
    if pivot.pivot_confirmed_at is None or pd.Timestamp(pivot.pivot_confirmed_at) >= day:
        return None
    if not previous <= pivot.pivot < current:
        return None
    setup = (pd.Timestamp(pivot.pivot_date), round(float(pivot.pivot), 8))
    if setup in replay.seen_setups:
        return None
    support = float(vcp.pattern.contractions[-1].low.price)
    risk = calculate_risk(float(prefix["close"].iloc[-1]), atr, support, 0, config)
    if variant in {"D", "E"} and not risk.eligible:
        return None
    score = score_candidate(trend, vcp, volume, pivot, risk, float(rank), config)
    settings = config.get("backtest", {})
    minimum = settings.get("min_score")
    if minimum is None and variant in {"D", "E"}:
        minimum = config.get("score", {}).get("min_watchlist", 70)
    if minimum is not None and score.total < minimum:
        return None
    replay.seen_setups.add(setup)
    return EntrySignal(day, float(pivot.pivot), float(pivot.buy_ceiling), atr, support, score.total, regime)


def _entry_at_open(signal, bar, cash, equity, session, costs, config, *, enforce_structure):
    if not np.isfinite(bar["volume"]) or bar["volume"] <= 0:
        return None
    factor = _price_factor(bar)
    quoted_open = _raw_price(bar, "open", factor)
    price = quoted_open * (1 + costs.slippage)
    lower = math.nextafter(signal.level * factor, -math.inf)
    upper = math.nextafter(signal.ceiling * factor, math.inf)
    if not lower <= quoted_open <= price <= upper:
        return None
    risk = calculate_risk(
        price, signal.atr * factor,
        signal.support * factor if enforce_structure and signal.support is not None else None,
        equity, config,
    )
    if not risk.eligible:
        return None
    shares = min(risk.quantity, math.floor(cash / (price * (1 + costs.commission))))
    if shares <= 0:
        return None
    invested = price * shares
    fees = invested * costs.commission
    return Position(
        signal, pd.Timestamp(bar.name), session, price, shares, shares, invested + fees, fees,
        price / factor, risk.stop / factor, risk.target_2r / factor, quoted_open, factor,
    )


def _add_sell(position, price, quantity, costs):
    execution = price * (1 - costs.slippage)
    gross = execution * quantity
    fee = gross * (costs.commission + costs.tax)
    net = gross - fee
    position.shares -= quantity
    position.fees += fee
    position.proceeds += net
    return execution, net


def _exit_on_bar(position, bar, session, exit_strategy, settings, final_session):
    factor = _price_factor(bar)
    quoted_open = _raw_price(bar, "open", factor)
    low, high = _raw_price(bar, "low", factor), _raw_price(bar, "high", factor)
    stop = position.stop * factor
    target = position.target * factor
    if exit_strategy == "3R":
        target = (position.target + (position.target - position.entry_basis) / 2) * factor
    target_active = exit_strategy != "TIME" and position.partial_date is None
    if quoted_open <= stop:
        return "STOP_GAP", quoted_open
    if target_active and quoted_open >= target:
        event = "PARTIAL" if exit_strategy == "PARTIAL_TRAIL" and position.shares >= 2 else "TARGET_GAP"
        return event, quoted_open
    if low <= stop:
        return "STOP", stop
    if target_active and high >= target:
        if exit_strategy == "PARTIAL_TRAIL" and position.shares >= 2:
            return "PARTIAL", max(target, quoted_open)
        return "TARGET", max(target, quoted_open)
    if session - position.entry_session + 1 >= int(settings.get("max_holding_sessions", 40)):
        return "TIME", _raw_price(bar, "close", factor)
    if final_session and settings.get("liquidate_on_end", True):
        return "END_OF_TEST", _raw_price(bar, "close", factor)
    return None


def _update_trailing_stop(position, bar, atr, settings):
    if position.partial_date is None or not np.isfinite(atr):
        return
    position.peak = max(position.peak, float(bar["high"]))
    distance = atr * float(settings.get("trailing_atr_multiple", 2.0))
    position.stop = max(position.stop, position.peak - distance)


def _trade_record(position, key, day, session, exit_price, reason, bars, failure_sessions):
    entry_index = bars.index.get_loc(position.entry_date)
    future = bars.iloc[entry_index + 1:entry_index + 1 + max(*FORWARD_SESSIONS, failure_sessions)]
    support = position.signal.support
    failed = None
    if support is not None:
        failure_window = bars.iloc[entry_index:entry_index + failure_sessions]
        if (failure_window["close"] < support).any():
            failed = True
        elif len(failure_window) == failure_sessions:
            failed = False
    pnl = position.proceeds - position.cost
    return {
        "symbol": key, "signal_date": position.signal.date, "entry_date": position.entry_date,
        "exit_date": day, "signal_score": position.signal.score, "regime": position.signal.regime,
        "entry_price": position.entry_price, "exit_price": exit_price, "initial_shares": position.initial_shares,
        "capital_used": position.cost, "fees": position.fees, "pnl": pnl, "return": pnl / position.cost,
        "holding_sessions": session - position.entry_session + 1, "exit_reason": reason,
        "partial_exit_date": position.partial_date, "partial_exit_price": position.partial_price,
        "breakout_failed": failed,
        **{
            f"forward_{n}": float(future["close"].iloc[n - 1] / position.entry_basis - 1)
            if len(future) >= n else None for n in FORWARD_SESSIONS
        },
    }


def run_backtest(
    histories: Mapping[str, pd.DataFrame],
    universe,
    config: Mapping,
    *,
    country: str,
    variant: str = "D",
    start=None,
    end=None,
    exit_strategy: str = "2R",
    benchmark_histories: Mapping[str, pd.DataFrame] | None = None,
    initial_equity: float | None = None,
    rs_histories: Mapping[str, pd.DataFrame] | None = None,
) -> BacktestResult:
    """Evaluate completed session signals and fill on the first following market session.

    Supply at least 252 earlier sessions for indicator warmup. ``rs_histories``
    can supply the wider same-country ranking universe for a smaller replay list.
    """
    country, variant, exit_strategy = country.upper(), variant.upper(), exit_strategy.upper()
    if country not in {"US", "KR"} or variant not in VARIANTS or exit_strategy not in EXIT_STRATEGIES:
        raise ValueError("지원하지 않는 국가, 비교 전략 또는 청산 전략입니다.")
    range_start = pd.Timestamp(start).normalize() if start is not None else None
    range_end = pd.Timestamp(end).normalize() if end is not None else None
    if range_start is not None and range_end is not None and range_start > range_end:
        raise ValueError("시작일은 종료일 이하여야 합니다.")
    settings = config.get("backtest", {})
    if initial_equity is None:
        initial_equity = float(_setting(settings, "initial_equity", country, 100_000 if country == "US" else 100_000_000))
    costs = FillCosts(*[
        float(_setting(settings, field, country, default)) / 10_000
        for field, default in [("commission_bps", 1), ("sell_tax_bps", 0), ("slippage_bps", 5)]
    ])
    position_limit = int(settings.get("max_positions", 10))
    failure_sessions = int(settings.get("breakout_failure_sessions", 20))
    benchmark_lag = int(settings.get("max_benchmark_lag_sessions", 5))
    warmup = max(253, int(settings.get("warmup_sessions", 252)) + 1)
    if not math.isfinite(initial_equity) or initial_equity <= 0:
        raise ValueError("초기 자본은 양수여야 합니다.")
    if position_limit < 1 or failure_sessions < 1 or int(settings.get("max_holding_sessions", 40)) < 1:
        raise ValueError("포지션 한도, 돌파 관찰 기간 및 최대 보유 기간은 1 이상이어야 합니다.")
    if benchmark_lag < 0:
        raise ValueError("시장 지수 데이터의 허용 지연 기간은 0 이상이어야 합니다.")
    if not all(math.isfinite(x) and 0 <= x < 1 for x in (costs.commission + costs.tax, costs.slippage)):
        raise ValueError("비용 가정은 0 bps 이상, 10,000 bps 미만이어야 합니다.")
    if costs.commission < 0 or costs.tax < 0:
        raise ValueError("수수료 및 세금 가정은 0 bps 이상이어야 합니다.")

    target_histories = _history_subset(histories, universe, country)
    rank_histories = target_histories if rs_histories is None else {**target_histories, **rs_histories}
    rank_histories = {key: bars.loc[:range_end] for key, bars in rank_histories.items() if not bars.empty}
    targets = {key: rank_histories[key] if rs_histories is None else bars.loc[:range_end]
               for key, bars in target_histories.items()}
    targets = {key: bars for key, bars in targets.items() if not bars.empty}
    country_benchmarks = set(BENCHMARKS[country])
    benchmarks = {key: bars.loc[:range_end] for key, bars in (benchmark_histories or {}).items()
                  if not bars.empty and key in country_benchmarks}
    warnings = [
        "현재 종목 목록을 사용한 과거 재생에는 상장폐지·편입 이력 누락으로 인한 생존 편향이 있을 수 있습니다.",
        "과최적화 점검에는 시간순 학습·검증 및 미사용 테스트를 함께 확인하세요.",
        "배당금과 분할 후 단주의 현금 정산은 성과에 포함하지 않습니다.",
    ]
    if rs_histories is None:
        warnings.append("상대강도는 제공된 같은 국가의 분석 종목 사이에서만 계산합니다.")
    if set(benchmarks) != country_benchmarks:
        warnings.append("일부 시장 지수의 이력이 없습니다. 시장 판정은 이용 가능한 지수만 사용합니다.")
    if any(not {"raw_open", "raw_high", "raw_low", "raw_close"}.issubset(bars.columns)
           and "split_factor" not in bars for bars in targets.values()):
        warnings.append("일부 종목의 실제 체결 가격을 복원할 정보가 없습니다. 해당 구간에서 가격 데이터의 기준을 사용합니다.")

    stock_sessions = pd.DatetimeIndex([])
    for bars in targets.values():
        stock_sessions = stock_sessions.union(bars.index)
    sessions = pd.DatetimeIndex([])
    if len(stock_sessions):
        actual_start = max(stock_sessions[0], range_start) if range_start is not None else stock_sessions[0]
        actual_end = min(stock_sessions[-1], range_end) if range_end is not None else stock_sessions[-1]
        if actual_start <= actual_end:
            sessions = exchange_sessions(country, actual_start, actual_end)
    if not len(sessions):
        warnings.append("선택한 국가와 기간에 사용할 종목 데이터가 없습니다.")
    if len(sessions) < 2 or sessions[-1] < sessions[0] + pd.DateOffset(years=5):
        warnings.append("사용 가능한 재생 기간이 5년보다 짧습니다.")
    warmup_starts = [bars.index[warmup - 1] for bars in targets.values() if len(bars) >= warmup]
    analysis_start = max(min(warmup_starts), sessions[0]) if warmup_starts and len(sessions) else None
    coverage = {
        "requested_start": range_start,
        "requested_end": range_end,
        "actual_start": sessions[0] if len(sessions) else None,
        "actual_end": sessions[-1] if len(sessions) else None,
        "first_eligible_session": analysis_start,
        "symbols": len(targets),
        "symbols_with_warmup": len(warmup_starts),
        "rank_symbols": len(rank_histories),
        "data_sources": ", ".join(sorted({bars.attrs.get("source", "입력 OHLCV") for bars in targets.values()})),
        "sessions": len(sessions),
        "warmup_sessions": warmup,
        "breakout_failure_sessions": failure_sessions,
        "initial_equity": initial_equity,
        "commission_bps": costs.commission * 10_000,
        "sell_tax_bps": costs.tax * 10_000,
        "slippage_bps": costs.slippage * 10_000,
    }
    mode = "strict" if variant in {"D", "E"} else "original"
    ranks = _ranks(rank_histories)
    regimes = _market_series(rank_histories, benchmarks, sessions, config, benchmark_lag)
    replay = _prepare_replay(targets, country, config, mode, variant)
    positions: dict[str, Position] = {}
    pending: dict[str, EntrySignal] = {}
    trade_records = []
    equity_records = []
    cash = marked_equity = initial_equity
    for session, day in enumerate(sessions):
        final_session = session == len(sessions) - 1
        opening_orders = sorted(pending, key=lambda key: (-(pending[key].score or 0), key))
        for key in opening_orders:
            if len(positions) >= position_limit:
                break
            bars = replay[key].bars
            if day in bars.index:
                position = _entry_at_open(
                    pending[key], bars.loc[day], cash, marked_equity, session, costs, config,
                    enforce_structure=variant in {"D", "E"},
                )
                if position is not None:
                    positions[key] = position
                    cash -= position.cost
        pending = {}

        for key, position in list(positions.items()):
            record = replay[key]
            if day not in record.bars.index:
                continue
            bar = record.bars.loc[day]
            factor = _price_factor(bar)
            if position.entry_date < day:
                split = position.price_factor / factor
                position.shares *= split
                position.price_factor = factor
            position.last_close = _raw_price(bar, "close", factor)
            if not np.isfinite(bar["volume"]) or bar["volume"] <= 0:
                continue
            event = _exit_on_bar(position, bar, session, exit_strategy, settings, final_session)
            if event is not None and event[0] == "PARTIAL":
                execution, proceeds = _add_sell(position, event[1], math.floor(position.shares / 2), costs)
                position.partial_date, position.partial_price = day, execution
                cash += proceeds
                event = _exit_on_bar(position, bar, session, exit_strategy, settings, final_session)
            if event is not None:
                reason, price = event
                execution, proceeds = _add_sell(position, price, position.shares, costs)
                cash += proceeds
                trade_records.append(_trade_record(position, key, day, session, execution, reason, record.bars, failure_sessions))
                del positions[key]
            else:
                _update_trailing_stop(position, bar, float(record.atr.at[day]), settings)

        marked_equity = cash + sum(position.shares * position.last_close for position in positions.values())
        equity_records.append((day, cash, marked_equity, len(positions)))
        if final_session or day not in ranks.index:
            continue
        for key, record in replay.items():
            if key in positions or day not in record.bars.index or key not in ranks.columns:
                continue
            location = int(record.bars.index.get_loc(day))
            if location + 1 < warmup:
                continue
            signal = _signal_for_day(record, location, day, country, variant, mode, ranks.at[day, key], regimes.at[day], config)
            if signal is not None:
                pending[key] = signal

    trades = pd.DataFrame(trade_records, columns=TRADE_COLUMNS)
    equity = pd.DataFrame(equity_records, columns=["date", "cash", "equity", "positions"]).set_index("date")
    if positions:
        warnings.append(f"종료일 미청산 포지션 {len(positions)}건은 마지막 관측 종가로 평가했습니다.")
    if variant == "E" and not regimes.isin(["BULLISH", "NEUTRAL"]).any():
        warnings.append("재생 구간에 시장 환경 필터를 통과한 거래일이 없습니다.")
    metrics = _performance(trades, equity, initial_equity, len(positions))
    return BacktestResult(variant, country, exit_strategy, trades, equity, metrics, coverage, tuple(warnings))


def compare_variants(histories, universe, config, *, variants=tuple(VARIANTS), **run_kwargs) -> dict[str, BacktestResult]:
    return {variant: run_backtest(histories, universe, config, variant=variant, **run_kwargs) for variant in variants}


def comparison_cases(variant: str = "D") -> dict[str, dict]:
    """One-at-a-time sensitivity cases, with the per-mode baseline left in config."""
    variant = variant.upper()
    mode = "strict" if variant in {"D", "E"} else "original"
    return {
        "baseline": {},
        **{f"low_plus_{percent}": {"trend": {mode: {"min_low_multiple": 1 + percent / 100}}}
           for percent in (30, 50, 100)},
        **{f"contractions_{count}": {"vcp": {"min_contractions": count, "max_contractions": count}}
           for count in range(2, 7) if variant != "A"},
        **{f"score_{points}": {"backtest": {"min_score": points}} for points in (70, 80, 90) if variant != "A"},
        **{f"breakout_volume_{ratio:.1f}": {"volume": {"breakout_confirm": ratio}}
           for ratio in (1, 1.5, 2) if variant in {"C", "D", "E"}},
        **{f"atr_{ratio:.1f}": {"risk": {"atr_multiple": ratio}} for ratio in (1.5, 2, 2.5)},
        **{f"max_loss_{percent}": {"risk": {"max_loss": percent / 100}} for percent in (5, 7, 10)},
    }


def parameter_sweep(histories, universe, config, *, cases=None, **run_kwargs) -> dict[str, BacktestResult]:
    if cases is None:
        cases = comparison_cases(run_kwargs.get("variant", "D"))
    return {
        name: run_backtest(histories, universe, _merge(config, override), **run_kwargs)
        for name, override in cases.items()
    }


def walk_forward(
    histories, universe, config, *, start, end, parameter_sets=None, train_years=2,
    validation_years=1, test_years=1, selection_metric="expectancy", selection_top_n=3, **run_kwargs,
) -> WalkForwardResult:
    """Roll train/validation windows and evaluate the chosen config once on a final holdout."""
    if min(train_years, validation_years, test_years, selection_top_n) < 1:
        raise ValueError("학습·검증·테스트 기간과 선별 개수는 1 이상이어야 합니다.")
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    holdout_start = end + pd.Timedelta(days=1) - pd.DateOffset(years=test_years)
    if start + pd.DateOffset(years=train_years + validation_years) > holdout_start:
        raise ValueError("학습, 검증, 미사용 테스트를 분리할 만큼 요청 기간이 충분하지 않습니다.")
    if parameter_sets is None:
        cases = comparison_cases(run_kwargs.get("variant", "D"))
        options = ("baseline", "atr_2.5", "breakout_volume_2.0", "score_80", "low_plus_50")
        parameter_sets = {case: cases[case] for case in options if case in cases}
    if not parameter_sets:
        raise ValueError("비교할 설정이 한 개 이상 필요합니다.")

    development = []
    train_start = start
    while True:
        validation_start = train_start + pd.DateOffset(years=train_years)
        validation_limit = validation_start + pd.DateOffset(years=validation_years)
        if validation_limit > holdout_start:
            break
        train_end = validation_start - pd.Timedelta(days=1)
        validation_end = validation_limit - pd.Timedelta(days=1)
        for name, override in parameter_sets.items():
            params = _merge(config, override)
            train = run_backtest(histories, universe, params, start=train_start, end=train_end, **run_kwargs)
            validation = run_backtest(histories, universe, params, start=validation_start, end=validation_end, **run_kwargs)
            if selection_metric not in train.metrics:
                raise ValueError(f"알 수 없는 선택 지표 {selection_metric}")
            development.append({
                "case": name, "train_start": train_start, "train_end": train_end,
                "validation_start": validation_start, "validation_end": validation_end,
                "train_value": train.metrics[selection_metric], "validation_value": validation.metrics[selection_metric],
                "train_trades": train.metrics["trade_count"], "validation_trades": validation.metrics["trade_count"],
            })
        train_start += pd.DateOffset(years=validation_years)

    table = pd.DataFrame(development)
    ranks = table.groupby("case").agg(train=("train_value", "mean"), validation=("validation_value", "mean"))
    finalists = ranks.sort_values("train", ascending=False, kind="stable").head(selection_top_n)
    if finalists["validation"].notna().any():
        chosen = finalists["validation"].idxmax()
    else:
        chosen = "baseline" if "baseline" in parameter_sets else next(iter(parameter_sets))
    holdout = run_backtest(histories, universe, _merge(config, parameter_sets[chosen]), start=holdout_start, end=end, **run_kwargs)
    return WalkForwardResult(chosen, table, holdout)


def write_backtest_report(path, results: BacktestResult | WalkForwardResult | Mapping[str, BacktestResult]) -> Path:
    """Write a standalone UTF-8 report with trade, period and equity details."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sections = []
    if isinstance(results, WalkForwardResult):
        sections.append(f"<h2>시간순 검증</h2><p>선정 설정 {escape(str(results.selected_case))}</p>" + results.development.to_html(index=False))
        results = {"미사용 테스트": results.holdout}
    elif isinstance(results, BacktestResult):
        results = {results.variant: results}
    comparison = pd.DataFrame({name: result.metrics for name, result in results.items()}).T
    if not comparison.empty:
        sections.append("<h2>성과 비교</h2>" + comparison.to_html(float_format=lambda x: f"{x:,.4f}", na_rep="—"))
    for name, result in results.items():
        info = escape(f"{result.country} · {VARIANTS[result.variant]} · {result.exit_strategy}")
        coverage = pd.DataFrame(list(result.coverage.items()), columns=["항목", "값"])
        warnings = "".join(f"<li>{escape(warning)}</li>" for warning in result.warnings)
        sections.append(
            f"<h2>{escape(str(name))}</h2><p>{info}</p><ul>{warnings}</ul>"
            + coverage.to_html(index=False, na_rep="—")
            + "<details open><summary>거래 내역</summary>" + result.trades.to_html(index=False, na_rep="—") + "</details>"
            + "<details><summary>일별 계좌 가치</summary>" + result.equity.to_html(na_rep="—") + "</details>"
        )
    target.write_text(
        "<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        "<title>버니동동 스케너 백테스트</title><style>"
        "body{background:#101824;color:#e9eef5;font:15px/1.55 system-ui,sans-serif;margin:3vw}"
        "table{display:block;overflow:auto;max-width:100%;border-collapse:collapse;margin:1rem 0}"
        "th,td{border:1px solid #304157;padding:6px 10px;white-space:nowrap;text-align:right}"
        "th{background:#25374b}summary{cursor:pointer;margin:1rem 0}h2{margin-top:2rem}"
        "</style></head><body><h1>버니동동 스케너 백테스트</h1>"
        "<p>일봉 마감 신호는 다음 거래일 시가에서 체결을 시도합니다. "
        "손절과 목표가의 순서가 불명확하면 손절을 먼저 적용합니다.</p>"
        "<p>후속 수익률은 진입 뒤 해당 거래일 종가 기준입니다. 돌파 실패는 진입 후 관찰 기간에 "
        "마지막 수축 저점 아래에서 종가가 마감한 경우입니다. 수익률 지표는 소수로 표시합니다.</p>"
        + "".join(sections) + "</body></html>", encoding="utf-8",
    )
    return target


def _performance(trades, equity, initial_equity, open_positions):
    returns = trades["return"].astype(float)
    winners = returns[returns > 0]
    losers = returns[returns < 0]
    gross_profit = float(trades.loc[returns > 0, "pnl"].sum())
    gross_loss = -float(trades.loc[returns < 0, "pnl"].sum())
    days = (equity.index[-1] - equity.index[0]).days if len(equity) >= 2 else 0
    ending = float(equity["equity"].iloc[-1]) if not equity.empty else initial_equity
    values = pd.Series([initial_equity, *equity["equity"].to_list()], dtype=float)
    daily_returns = values.pct_change().dropna()
    volatility = float(daily_returns.std())
    consecutive = max_consecutive = 0
    for result in returns:
        consecutive = consecutive + 1 if result < 0 else 0
        max_consecutive = max(max_consecutive, consecutive)
    resolved = trades["breakout_failed"].dropna()
    return {
        "trade_count": len(trades), "open_positions": open_positions,
        "win_rate": len(winners) / len(trades) if len(trades) else None,
        "average_return": float(returns.mean()) if not returns.empty else None,
        "average_loss": float(losers.mean()) if not losers.empty else None,
        "payoff_ratio": float(winners.mean() / -losers.mean()) if len(winners) and len(losers) else None,
        "profit_factor": gross_profit / gross_loss if gross_loss else (math.inf if gross_profit else None),
        "expectancy": float(returns.mean()) if not returns.empty else None,
        "expectancy_cash": float(trades["pnl"].mean()) if not trades.empty else None,
        "total_return": ending / initial_equity - 1,
        "cagr": (ending / initial_equity) ** (365.25 / days) - 1 if days and ending > 0 else None,
        "max_drawdown": float((values / values.cummax() - 1).min()),
        "sharpe": float(daily_returns.mean() / volatility * math.sqrt(252)) if volatility > 0 else None,
        "average_holding_sessions": float(trades["holding_sessions"].mean()) if not trades.empty else None,
        "max_consecutive_losses": max_consecutive,
        "breakout_failure_rate": float(resolved.mean()) if not resolved.empty else None,
        "breakout_outcomes_observed": len(resolved),
        **{
            f"average_forward_{n}": float(trades[f"forward_{n}"].dropna().mean())
            if trades[f"forward_{n}"].notna().any() else None for n in FORWARD_SESSIONS
        },
    }

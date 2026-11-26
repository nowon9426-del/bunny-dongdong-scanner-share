"""Wire together universe, validated prices, strategies, market state, and history."""

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import completed_weekly, exchange_calendar, latest_closed_session
from .data_provider import DataProvider, DataResult, normalize_ohlcv
from .indicators import wilder_atr
from .market_regime import BENCHMARKS, evaluate_market
from .pivot_detector import evaluate_pivot
from .relative_strength import latest_rs_raw, percentile_rank
from .risk_manager import calculate_risk
from .scoring import score_candidate
from .trend_template import evaluate_trend
from .universe import Symbol, load_universe
from .vcp_detector import VCPResult, detect_vcp
from .volume_analysis import analyze_volume
from .watchlist import breakout_outcomes, get_snapshot, read_signals, read_watchlist, record_scan, save_snapshot


log = logging.getLogger(__name__)
_STATUS_ORDER = {"READY": 0, "WATCH": 1, "FORMING": 2, "CONFIRMED": 3, "TRIGGERED": 4}


def iso_day(value):
    return pd.Timestamp(value).date().isoformat() if value is not None and not pd.isna(value) else None


def numeric(value):
    return float(value) if value is not None and np.isfinite(value) else None


def country_session(country, as_of=None):
    latest = latest_closed_session(country)
    if as_of is None:
        return latest
    target = min(latest, pd.Timestamp(as_of))
    return exchange_calendar(country).date_to_session(target, direction="previous")


def benchmark_symbols(country):
    return [Symbol(key, key, country, "INDEX", key) for key in BENCHMARKS[country]]


def tracked_symbol(row):
    return Symbol(row["ticker"], row["name"], row["country"], row["exchange"], row["symbol"])


class LocalCsvProvider:
    """Read explicitly supplied OHLCV files for offline replay and smoke testing."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def fetch_many(self, symbols, start, end, *, refresh=False):
        return {symbol.key: self.fetch(symbol, start, end, refresh=refresh) for symbol in symbols}

    def fetch(self, symbol, start, end, *, refresh=False):
        path = self.directory / f"{symbol.key}.csv"
        try:
            raw = pd.read_csv(path, index_col="date", parse_dates=True)
            bars, warnings = normalize_ohlcv(raw)
        except (OSError, ValueError, KeyError) as exc:
            return DataResult(symbol, pd.DataFrame(), "LOCAL_CSV", "", (), str(exc))
        bars = bars.loc[start:end].copy()
        return DataResult(
            symbol, bars, f"LOCAL_CSV ({path.name})",
            pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat(),
            (*warnings, "로컬 CSV의 기업행동 및 실제 체결가 기준을 확인할 수 없습니다."),
            "요청 기간의 데이터 없음" if bars.empty else None,
        )

    @staticmethod
    def cross_check(result):
        return ("로컬 CSV의 독립 데이터 교차 검증을 수행하지 않았습니다.",)


def _analyze(result, session, rs, rs_session, market, config, mode, signals):
    symbol, bars = result.symbol, result.frame
    actual_session = iso_day(bars.index[-1])
    stale = actual_session != session
    warnings = list(result.warnings)
    if symbol.listing_warning:
        warnings.append(symbol.listing_warning)
    if stale:
        warnings.append(f"최종 거래일 누락 ({actual_session} / {session})")
    trend = evaluate_trend(bars, rs, symbol.country, config, mode)
    pattern_result = VCPResult(None, None, (), ("Trend Template 선행 필터",))
    if trend.passed:
        weekly = completed_weekly(bars, symbol.country)
        pattern_result = detect_vcp(bars, weekly, config, mode)
    else:
        weekly = None
    pattern = pattern_result.pattern or pattern_result.forming
    developing = pattern_result.forming
    setup_id = iso_day(pattern.pivot_date) if pattern else None
    signal = signals.get((symbol.key, setup_id))
    volume = analyze_volume(bars, pattern, config, weekly=weekly)
    pivot = evaluate_pivot(
        bars, pattern_result, volume, config, mode, trend_passed=trend.passed,
        previously_triggered=bool(signal),
    )
    last = bars.iloc[-1]
    raw_close = numeric(last.get("raw_close"))
    factor = raw_close / last["close"] if raw_close is not None else 1.0
    atr = numeric(wilder_atr(bars, config["risk"]["atr_period"]).iloc[-1]) if pattern else None
    support = pattern.contractions[-1].low.price if pattern and pattern.contractions else None
    planned_entry = pivot.pivot
    if pivot.in_buy_zone:
        planned_entry = max(pivot.pivot, float(last["close"]))
    risk = calculate_risk(
        planned_entry * factor if planned_entry is not None else None,
        atr * factor if atr is not None else None,
        support * factor if support is not None else None,
        config["risk"]["account_equity"][symbol.country], config,
    )
    score = score_candidate(trend, pattern_result, volume, pivot, risk, rs, config)
    blocked_by_market = config["market"]["use_filter"] and market.regime in {"BEARISH", "UNKNOWN"}
    segments = []
    if pattern:
        segments = [{
            "high_date": iso_day(c.high.date), "low_date": iso_day(c.low.date),
            "high_confirmed": iso_day(c.high.confirmed_at), "low_confirmed": iso_day(c.low.confirmed_at),
            "high": c.high.price * factor, "low": c.low.price * factor,
            "depth": c.depth, "reduction": c.reduction, "duration": c.duration,
        } for c in pattern.contractions]
    status_reason = pivot.reason
    if not trend.passed and trend.reasons:
        status_reason = "Trend Template 필수 조건 미달 · " + " / ".join(trend.reasons)
    if blocked_by_market:
        status_reason += " · 시장 환경 필터"
    if market.regime == "BEARISH":
        status_reason += " · 약세 시장"
    if not result.verified_raw:
        warnings.append("실제 체결가 기준 확인 제한")
    if rs_session != session:
        warnings.append(f"RS 비교 모집단 기준일 {rs_session or '없음'}")
    return {
        "symbol": symbol.key, "ticker": symbol.ticker, "name": symbol.name,
        "country": symbol.country, "exchange": symbol.exchange, "mode": mode,
        "session": actual_session, "requested_session": session, "stale": stale,
        "source": result.source, "fetched_at": result.fetched_at, "bars": len(bars),
        "first_bar": iso_day(bars.index[0]), "listing_source": symbol.listing_source,
        "listing_updated_at": symbol.listing_updated_at, "data_warnings": list(dict.fromkeys(warnings)),
        "data_status": "DATA_WARNING" if warnings else "OK",
        "market_regime": market.regime, "trend_passed": trend.passed,
        "trend_metrics": trend.metrics, "trend_reasons": trend.reasons, "trend_checks": trend.checks,
        "rs": rs, "rs_session": rs_session, "vcp_found": pattern_result.pattern is not None,
        "vcp_forming": developing is not None,
        "pending_depth": developing.pending_depth if developing else None,
        "pending_duration": developing.pending_duration if developing else None,
        "vcp_method": pattern.method if pattern else None,
        "vcp_sensitivity": pattern.sensitivity if pattern else None,
        "vcp_rationale": pattern.rationale if pattern else pattern_result.reasons,
        "vcp_alternatives": [{
            "method": item.method, "sensitivity": item.sensitivity, "quality": item.quality,
            "pivot_date": iso_day(item.pivot_date), "contractions": len(item.contractions),
        } for item in pattern_result.candidates[:15]],
        "contractions": len(segments), "segments": segments,
        "status": pivot.status, "status_reason": status_reason, "setup_id": setup_id,
        "pivot": pivot.pivot * factor if pivot.pivot is not None else None,
        "pivot_date": iso_day(pivot.pivot_date), "pivot_confirmed_at": iso_day(pivot.pivot_confirmed_at),
        "breakout_date": iso_day(pivot.breakout_date), "confirmed_date": iso_day(pivot.confirmed_date),
        "pivot_distance": numeric(pivot.distance),
        "buy_ceiling": pivot.buy_ceiling * factor if pivot.buy_ceiling is not None else None,
        "support": support * factor if support is not None else None,
        "price": float(last["close"] * factor), "price_factor": float(factor),
        "dryup_ratio": numeric(volume.dryup_ratio), "breakout_ratio": numeric(volume.breakout_ratio),
        "volume": asdict(volume), "score": score.total, "grade": score.grade,
        "score_components": score.components, "score_reasons": score.reasons,
        "risk": asdict(risk), "stop": risk.stop, "planned_entry": risk.entry,
        "actionable": bool(
            pivot.buyable and risk.eligible and trend.passed and not blocked_by_market
            and not stale and result.verified_raw and not symbol.suspended
            and last["volume"] > 0
            and iso_day(pivot.breakout_date) == actual_session
            and score.total >= config["score"]["min_watchlist"]
        ),
        "new_signal": False,
    }


def run_scan(config, cache_dir, *, countries=("KR", "US"), scope="full", mode=None, db=None,
             symbols=None, as_of=None, provider=None, refresh=False, retry_keys=(), base_results=None,
             progress=None, session_limits=None):
    mode = mode or config["mode"]
    provider = provider or DataProvider(config, cache_dir)
    sample = symbols is not None and scope != "watchlist"
    live = db is not None and as_of is None and not sample
    rows, problems, regimes, price_results = [], [], {}, {}
    targets = {}
    population = {}
    listed_total = 0
    signals = read_signals(db, mode) if live else {}
    tracked = read_watchlist(db, mode) if live else []
    by_symbol = {row["symbol"]: row for row in tracked}
    for country in countries:
        session = (session_limits or {}).get(country)
        if session is None:
            session = country_session(country, as_of)
        day = iso_day(session)
        targets[country] = day
        try:
            universe = (
                [symbol for symbol in symbols if symbol.country == country] if symbols is not None else
                [tracked_symbol(item) for item in tracked if item["country"] == country]
                if scope == "watchlist" else
                load_universe(country, config, cache_dir, refresh=refresh)
            )
        except (RuntimeError, ValueError, OSError) as exc:
            problems.append({"symbol": "", "country": country, "error": str(exc), "stage": "universe"})
            universe = []
        listed_total += len(universe)
        requested = [*universe, *benchmark_symbols(country)]
        start = session - pd.DateOffset(years=config["data"]["history_years"])
        reusable = base_results or {}
        fetch = [symbol for symbol in requested if symbol.key not in reusable or symbol.key in retry_keys]
        if retry_keys:
            forced = [symbol for symbol in fetch if symbol.key in retry_keys]
            normal = [symbol for symbol in fetch if symbol.key not in retry_keys]
            results = provider.fetch_many(forced, start, session, refresh=True)
            results.update(provider.fetch_many(normal, start, session, refresh=refresh))
        else:
            results = provider.fetch_many(fetch, start, session, refresh=refresh)
        results = {symbol.key: results.get(symbol.key, reusable.get(symbol.key)) for symbol in requested}
        price_results.update(results)
        frames, eligible, benchmark_frames = {}, {}, {}
        for symbol in requested:
            result = results[symbol.key]
            if result is None or result.error or result.frame.empty:
                problems.append({
                    "symbol": symbol.key, "country": country, "stage": "benchmark" if symbol.exchange == "INDEX" else "prices",
                    "error": result.error if result and result.error else "OHLCV 없음",
                    "source": result.source if result else "", "fetched_at": result.fetched_at if result else "",
                })
            elif symbol.exchange == "INDEX":
                if iso_day(result.frame.index[-1]) == day:
                    benchmark_frames[symbol.key] = result.frame
            else:
                frames[symbol.key] = result.frame
                if iso_day(result.frame.index[-1]) == day:
                    eligible[symbol.key] = result.frame
        outcomes = breakout_outcomes(db, mode, country, eligible, day, config) if live else {}
        rs_session = day
        current_raw = {key: value for key, bars in eligible.items()
                       if (value := latest_rs_raw(bars["close"])) is not None}
        breadth_session = day
        breadth_reference = None
        if scope == "watchlist":
            rs_session, reference = get_snapshot(db, "RS", country, day)
            breadth_session, breadth_reference = get_snapshot(db, "BREADTH", country, day)
            rank_input = {**reference, **current_raw} if reference else {}
        else:
            rank_input = current_raw
        ranks = percentile_rank(pd.Series(rank_input, dtype=float))
        population[country] = len(ranks)
        market = evaluate_market(
            country, eligible if scope != "watchlist" else {}, benchmark_frames, config, outcomes,
            breadth_reference=breadth_reference, breadth_session=breadth_session,
        )
        regimes[country] = asdict(market)
        if live and scope == "full" and current_raw:
            save_snapshot(db, "RS", country, day, current_raw)
            save_snapshot(db, "BREADTH", country, day, asdict(market))
        for symbol in universe:
            if symbol.key not in frames:
                continue
            try:
                row = _analyze(
                    results[symbol.key], day, numeric(ranks.get(symbol.key)) if symbol.key in current_raw else None,
                    rs_session, market, config, mode, signals,
                )
            except (ValueError, TypeError, KeyError) as exc:
                log.exception("분석 실패: %s", symbol.key)
                problems.append({"symbol": symbol.key, "country": country, "stage": "analysis", "error": str(exc)})
                continue
            if sample:
                row["data_warnings"].append("부분 표본 RS 및 시장 참여율")
                row["data_status"] = "DATA_WARNING"
                row["actionable"] = False
            if row["actionable"] and scope == "watchlist" and (
                rs_session is None or pd.Timestamp(day) - pd.Timestamp(rs_session) > pd.Timedelta(days=10)
            ):
                row["actionable"] = False
                row["status_reason"] += " · 전체 시장 RS 기준표 갱신 필요"
            prior = by_symbol.get(row["symbol"])
            if prior and row["status"] == "INVALIDATED" and not row["stale"]:
                earlier = signals.get((row["symbol"], prior["setup_id"]))
                bars = frames[row["symbol"]]
                if earlier and earlier["support"] and earlier["first_date"] in bars.index:
                    first = bars.loc[earlier["first_date"]]
                    support = earlier["support"] * first["close"] / first.get("raw_close", first["close"])
                    if bars.loc[earlier["first_date"]:, "close"].lt(support).any():
                        row["status"] = "FAILED"
                        row["status_reason"] = "기록된 돌파 셋업의 마지막 수축 지지선 이탈"
            rows.append(row)
        if progress:
            progress(country, len(universe), len(frames))
    rows.sort(key=lambda row: (_STATUS_ORDER.get(row["status"], 9), -row["score"],
                               abs(row["pivot_distance"]) if row["pivot_distance"] is not None else 1))
    verify = [row for row in rows if row["status"] in {"READY", "CONFIRMED"} or row["actionable"]]
    for row in verify[:config["data"]["cross_check_top"]]:
        warnings = provider.cross_check(price_results[row["symbol"]])
        if warnings:
            row["data_warnings"].extend(warnings)
            row["data_status"] = "DATA_WARNING"
            if any("편차" in warning for warning in warnings):
                row["actionable"] = False
                row["status_reason"] += " · 독립 공급원 수치 확인 필요"
    if live:
        record_scan(db, mode, rows, config)
    return {
        "rows": rows, "problems": problems, "markets": regimes, "prices": price_results,
        "config": config,
        "summary": {
            "targets": targets, "mode": mode, "scope": "sample" if sample else scope,
            "analyzed": len(rows), "listed": listed_total,
            "data_success": sum(
                item is not None and item.symbol.exchange != "INDEX" and not item.error and not item.frame.empty
                for item in price_results.values()
            ),
            "data_failed": sum(item["stage"] == "prices" for item in problems),
            "trend_passed": sum(row["trend_passed"] for row in rows),
            "vcp_found": sum(row["vcp_found"] for row in rows),
            "grade_s": sum(row["grade"] == "S" for row in rows),
            "grade_a": sum(row["grade"] == "A" for row in rows),
            "ready": sum(row["status"] == "READY" for row in rows),
            "confirmed": sum(row["status"] == "CONFIRMED" and row["confirmed_date"] == row["session"]
                             and not row["stale"] for row in rows),
            "rs_population": population, "updated_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        },
    }

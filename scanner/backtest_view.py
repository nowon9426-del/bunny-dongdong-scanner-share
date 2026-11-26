"""Streamlit entry point for historical replay and comparison reports."""

from datetime import date
import re

import pandas as pd
import streamlit as st

from .backtest import (
    EXIT_STRATEGIES, VARIANTS, WalkForwardResult, compare_variants, comparison_cases,
    parameter_sweep, run_backtest, walk_forward, write_backtest_report,
)
from .pipeline import benchmark_symbols, country_session
from .universe import load_universe


_WORKFLOWS = ("단일 전략", "전략 A–E 비교", "청산 방식 비교", "민감도 분석", "Walk-forward")
_EXITS = {"2R": "2R 청산", "3R": "3R 청산", "PARTIAL_TRAIL": "2R 부분 청산 및 추적 손절", "TIME": "최대 보유 기간"}
_METRICS = {
    "trade_count": "거래 횟수", "open_positions": "미청산", "win_rate": "승률", "average_return": "평균 수익률",
    "average_loss": "평균 손실률", "payoff_ratio": "평균 손익비", "profit_factor": "Profit Factor",
    "expectancy": "기대 수익률", "expectancy_cash": "거래당 기대 손익", "total_return": "누적 수익률", "cagr": "CAGR",
    "max_drawdown": "최대 낙폭", "sharpe": "Sharpe Ratio", "average_holding_sessions": "평균 보유 거래일",
    "max_consecutive_losses": "최대 연속 손실", "breakout_failure_rate": "돌파 실패율",
    "breakout_outcomes_observed": "돌파 결과 확인 건수", **{f"average_forward_{n}": f"{n}거래일 후 평균 수익률" for n in (5, 10, 20, 40)},
}


def _country_cost(settings, name, country):
    value = settings.get(name, 0)
    return float(value.get(country, 0) if isinstance(value, dict) else value)


def _data_rows(responses):
    return pd.DataFrame([
        {"종목": key, "출처": result.source, "수집 시각": result.fetched_at,
         "첫 거래일": result.frame.index[0].date() if not result.frame.empty else None,
         "마지막 거래일": result.frame.index[-1].date() if not result.frame.empty else None,
         "수집 실패": result.error, "경고": " / ".join(result.warnings)}
        for key, result in responses.items()
    ])


def _perform(context, country, start, end, ticker_text, limit, full_rank, workflow, variant, exit_method, cases, costs):
    universe = load_universe(country, context.config, context.cache_dir)
    requested = set(re.split(r"[\s,]+", ticker_text.strip().upper())) - {""}
    if requested:
        selected = [symbol for symbol in universe if requested.intersection({symbol.ticker.upper(), symbol.key.upper()})]
        recognized = {name for symbol in selected for name in (symbol.ticker.upper(), symbol.key.upper())}
        unknown = sorted(requested - recognized)
    else:
        selected, unknown = (universe[:limit] if limit else universe), []
    if not selected:
        raise ValueError("설정한 거래소·종목 유형 조건에서 요청한 종목이 없습니다.")
    stock_symbols = universe if full_rank else selected
    since = pd.Timestamp(start) - pd.DateOffset(years=2)
    through = country_session(country, end)
    if through < pd.Timestamp(start):
        raise ValueError("선택한 기간에 마감된 거래일이 없습니다.")
    progress = st.empty()
    progress.info(f"종목 {len(stock_symbols):,}개와 시장 지수의 일봉을 수집합니다.")
    stocks = context.provider.fetch_many(stock_symbols, since, through)
    benchmarks = context.provider.fetch_many(benchmark_symbols(country), since, through)
    quality = _data_rows({**stocks, **benchmarks})
    available = {key: result.frame for key, result in stocks.items() if not result.error and not result.frame.empty}
    stock_history = {symbol.key: available[symbol.key] for symbol in selected if symbol.key in available}
    if not stock_history:
        progress.empty()
        return None, quality, unknown, None, len(selected), 0
    benchmark_history = {key: result.frame for key, result in benchmarks.items() if not result.error and not result.frame.empty}
    config = {**context.config, "backtest": {**context.config.get("backtest", {}), **costs}}
    kwargs = {
        "country": country, "start": start, "end": through, "benchmark_histories": benchmark_history,
        "rs_histories": available if full_rank else None,
    }
    positional = (stock_history, selected, config)
    progress.info(f"{len(stock_history):,}개 종목의 마감 신호와 다음 거래일 체결을 재생합니다.")
    if workflow == "전략 A–E 비교":
        report = compare_variants(*positional, exit_strategy=exit_method, **kwargs)
    elif workflow == "청산 방식 비교":
        report = {method: run_backtest(*positional, variant=variant, exit_strategy=method, **kwargs) for method in EXIT_STRATEGIES}
    elif workflow == "민감도 분석":
        report = parameter_sweep(*positional, cases=cases, variant=variant, exit_strategy=exit_method, **kwargs)
    elif workflow == "Walk-forward":
        report = walk_forward(*positional, variant=variant, exit_strategy=exit_method, **kwargs)
    else:
        report = {variant: run_backtest(*positional, variant=variant, exit_strategy=exit_method, **kwargs)}
    now = pd.Timestamp.now(tz="Asia/Seoul")
    directory = context.root / "results" / now.date().isoformat()
    path = directory / "backtest_report.html"
    if path.exists():
        path = directory / f"backtest_report_{now:%H%M%S_%f}.html"
    write_backtest_report(path, report)
    progress.empty()
    return report, quality, unknown, path, len(selected), len(stock_history)


def render_backtest(context):
    st.caption("현재 상장 목록을 사용합니다. 당시 상장·상장폐지 이력이 빠질 수 있으며 일부 종목만 수집하면 상대강도와 시장 폭도 해당 표본으로 계산합니다.")
    controls = st.columns(3)
    country = controls[0].selectbox("시장", ("US", "KR"), key="backtest_country", format_func=lambda x: {"US": "미국", "KR": "한국"}[x])
    workflow = controls[1].selectbox("실험", _WORKFLOWS, key="backtest_workflow")
    variant = controls[2].selectbox("전략", tuple(VARIANTS), index=3, key="backtest_variant",
                                    format_func=lambda x: f"{x} · {VARIANTS[x]}", disabled=workflow == "전략 A–E 비교")
    with st.form("backtest_request"):
        left, middle, right = st.columns(3)
        start = left.date_input("시작일", date(2016, 1, 1), min_value=date(2003, 1, 1), key="backtest_start")
        end = middle.date_input("종료일", country_session(country).date(), key=f"backtest_end_{country}")
        exit_method = right.selectbox("청산 방식", EXIT_STRATEGIES, format_func=_EXITS.get,
                                      disabled=workflow == "청산 방식 비교")
        ticker_text = st.text_input("종목 지정", placeholder="AAPL, MSFT 또는 005930, 000660")
        size_col, rank_col = st.columns(2)
        limit = int(size_col.number_input("종목 미지정 시 분석 범위", min_value=0, value=30, step=1,
                                         help="0은 현재 상장 목록 전체입니다. 제한 시 거래소·종목코드 순으로 앞에서 선택합니다."))
        full_rank = rank_col.checkbox("시장 전체로 RS·시장 폭 계산", help="선택 시 거래 시뮬레이션 범위와 별개로 상장 목록 전체의 일봉을 수집합니다.")
        cases = None
        if workflow == "민감도 분석":
            all_cases = comparison_cases(variant)
            defaults = [case for case in ("baseline", "breakout_volume_2.0", "max_loss_7") if case in all_cases]
            case_names = st.multiselect("비교 설정", list(all_cases), default=defaults, key=f"backtest_cases_{variant}")
            cases = {key: all_cases[key] for key in case_names}
        if workflow == "Walk-forward":
            st.caption("2년 학습과 1년 검증 구간을 이동한 뒤 최종 1년을 미사용 테스트로 평가합니다.")
        cost_columns = st.columns(3)
        baseline = context.config.get("backtest", {})
        costs = {
            name: cost_columns[index].number_input(label, min_value=0.0, max_value=9999.0,
                                                  value=_country_cost(baseline, name, country), key=f"backtest_{name}_{country}")
            for index, (name, label) in enumerate((
                ("commission_bps", "수수료 (bps)"), ("sell_tax_bps", "매도세 (bps)"), ("slippage_bps", "슬리피지 (bps)"),
            ))
        }
        run = st.form_submit_button("백테스트 실행", type="primary")
    if run:
        st.session_state.pop("bunny_backtest_result", None)
        if end < start or cases == {}:
            st.error("시작일과 종료일 또는 비교 설정을 확인하세요.")
        else:
            try:
                st.session_state["bunny_backtest_result"] = _perform(
                    context, country, start, end, ticker_text, limit, full_rank, workflow, variant, exit_method, cases, costs,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"백테스트를 실행하지 못했습니다. {exc}")
    if "bunny_backtest_result" not in st.session_state:
        return
    result, quality, unknown, path, requested_count, received_count = st.session_state["bunny_backtest_result"]
    if unknown:
        st.warning("현재 상장 목록에서 조회되지 않은 종목 " + ", ".join(unknown))
    st.caption(f"재생 대상 {requested_count:,}개 중 유효 일봉 수신 {received_count:,}개")
    with st.expander("수집 상태 및 가격 기준", expanded=result is None):
        st.dataframe(quality, width="stretch", hide_index=True)
    if result is None:
        st.error("재생 대상 종목의 유효 일봉이 없습니다.")
        return
    if isinstance(result, WalkForwardResult):
        st.subheader("시간순 검증")
        st.caption(f"선정 설정 {result.selected_case}")
        st.dataframe(result.development, width="stretch", hide_index=True)
        series = {"미사용 테스트": result.holdout}
    else:
        series = result
    st.subheader("성과")
    st.dataframe(pd.DataFrame({name: replay.metrics for name, replay in series.items()}).T.rename(columns=_METRICS), width="stretch")
    st.caption("수익률 지표는 소수 단위입니다. 예를 들어 0.10은 10%입니다.")
    values = pd.DataFrame({name: replay.equity["equity"] for name, replay in series.items()})
    if not values.empty:
        st.line_chart(values, x_label="거래일", y_label="계좌 가치")
    with st.expander("재생 범위 및 주의사항"):
        for name, replay in series.items():
            start, end = replay.coverage["actual_start"], replay.coverage["actual_end"]
            period = f"{start.date()} ~ {end.date()}" if start is not None and end is not None else "재생 가능 날짜 없음"
            st.write(f"{name} · {replay.country} · {period} · 거래일 {replay.coverage['sessions']:,}일")
            first = replay.coverage["first_eligible_session"]
            if first is not None and first > start:
                st.caption(f"지표에 필요한 첫 거래일 {first.date()}")
        for warning in dict.fromkeys(note for replay in series.values() for note in replay.warnings):
            st.caption(warning)
    label = st.selectbox("거래 내역", tuple(series), key="backtest_trades")
    st.dataframe(series[label].trades, width="stretch", hide_index=True)
    if path is not None:
        st.download_button("HTML 보고서 다운로드", path.read_bytes(), file_name=path.name, mime="text/html", key="backtest_html")
        st.caption(f"저장 경로 {path.relative_to(context.root)}")

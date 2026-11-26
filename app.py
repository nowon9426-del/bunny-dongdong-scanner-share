"""Streamlit entry point for 버니동동 스케너."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from scanner.chart_generator import make_chart
from scanner.cli import _log_config, parse_symbol
from scanner.data_provider import DataProvider
from scanner.database import Database
from scanner.exports import export_scan, report_directory, result_table
from scanner.pipeline import country_session, run_scan, tracked_symbol
from scanner.portfolio_monitor import add_position, close_position, monitor_position, read_positions
from scanner.settings import ROOT, load_config, save_config
from scanner.watchlist import read_history, read_watchlist


PAGES = (
    "전체 시장 스캔", "VCP 돌파 준비 종목", "금일 돌파 종목", "관심종목", "보유종목 모니터링",
    "백테스트", "시장 환경", "데이터 상태", "전략 설정",
)
SORT = {"준비 상태": None, "점수": "score", "Pivot 접근도": "pivot_distance",
        "돌파 거래량": "breakout_ratio", "Dry-up": "dryup_ratio", "상대강도": "rs"}
SCORES = {"trend": "추세", "vcp": "VCP", "volume": "거래량", "rs": "상대강도",
          "pivot": "Pivot 접근도", "time": "시간 수축", "risk": "위험 관리"}
METRICS = {
    "analyzed": "전체 분석", "data_success": "수집 성공", "data_failed": "수집 실패",
    "trend_passed": "Trend Template 통과", "vcp_found": "VCP 발견", "grade_s": "S등급",
    "grade_a": "A등급", "ready": "READY", "confirmed": "금일 CONFIRMED",
}
REGIMES = {"BULLISH": "강세", "NEUTRAL": "중립", "BEARISH": "약세", "UNKNOWN": "자료 부족"}
WATCH_LABELS = {
    "ticker": "종목", "name": "종목명", "country": "국가", "exchange": "거래소",
    "first_date": "최초 발견일", "first_score": "최초 점수", "first_pivot": "최초 Pivot",
    "latest_date": "최신 세션", "latest_score": "최신 점수", "latest_pivot": "최신 Pivot",
    "status": "상태", "contractions": "수축 횟수", "dryup": "Dry-up",
    "breakout_date": "돌파일", "removal_reason": "제외·재검토 사유", "review": "재검토",
    "session": "세션", "score": "점수", "reason": "사유",
}


@dataclass
class AppContext:
    config: dict
    root: Path
    cache_dir: Path
    db: Database | None
    provider: DataProvider


def _file_download(path, label, mime):
    if path and path.is_file():
        st.download_button(label, path.read_bytes(), file_name=path.name, mime=mime, key=str(path))


def _last_scan(root):
    if "scan_result" in st.session_state:
        return st.session_state.scan_result, st.session_state.scan_directory
    results = root / "results"
    live = [*results.glob("*/scan_summary.json"), *results.glob("*/scheduled_*/scan_summary.json")]
    samples = [*results.glob("*/sample*/scan_summary.json"), *results.glob("*/replay/scan_summary.json")]
    newest = lambda path: path.stat().st_mtime
    paths = [*sorted(live, key=newest, reverse=True)[:8], *sorted(samples, key=newest, reverse=True)[:4]]
    if len(paths) > 1:
        selected = st.sidebar.selectbox("저장된 스캔", paths, format_func=lambda path: str(path.parent.relative_to(results)))
        paths = [selected]
    for summary in paths:
        try:
            saved = json.loads((summary.parent / "scan_details.json").read_text(encoding="utf-8"))
            saved["summary"] = json.loads(summary.read_text(encoding="utf-8"))
            saved["prices"] = {}
            failure_path = summary.parent / "failed_tickers.csv"
            saved["problems"] = pd.read_csv(failure_path, keep_default_na=False).to_dict("records")
            return saved, summary.parent
        except (OSError, ValueError):
            continue
    return None, None


def _execute_scan(context, params, *, retry_keys=(), base_results=None):
    with st.status("시세 수집 및 전략 분석 중", expanded=True) as status:
        result = run_scan(
            context.config, context.cache_dir, provider=context.provider, db=context.db,
            **params, retry_keys=retry_keys, base_results=base_results,
            progress=lambda country, total, success: status.write(f"{country} · {success:,}/{total:,}종목 수집"),
        )
        day = pd.Timestamp.now(tz="Asia/Seoul").date().isoformat()
        output = report_directory(context.root / "results", day, result["summary"]["scope"])
        export_scan(result, output, context.config)
        status.update(label=f"분석 {result['summary']['analyzed']:,}종목 · {output.name}", state="complete")
    st.session_state.scan_result = result
    st.session_state.scan_directory = output
    st.session_state.scan_parameters = params
    return result, output


def _scan_controls(context):
    with st.form("scan"):
        left, right = st.columns(2)
        countries = left.multiselect("대상 국가", ["KR", "US"], default=["KR", "US"])
        scope = right.selectbox("범위", ["full", "watchlist"], format_func=lambda key: {
            "full": "전체 상장 종목", "watchlist": "등록 관심종목만",
        }[key])
        sample = st.text_input("시험 실행 종목", placeholder="예  NASDAQ:AAPL KOSPI:005930")
        refresh = st.checkbox("상장 목록과 가격 캐시 갱신")
        run = st.form_submit_button("스캔 실행", type="primary")
    if not run:
        return None
    if not countries:
        st.error("분석할 국가를 선택하세요.")
        return None
    try:
        symbols = [parse_symbol(token) for token in sample.replace(",", " ").split()] or None
        if symbols and (scope == "watchlist" or any(sym.country not in countries for sym in symbols)):
            raise ValueError("시험 종목은 전체 스캔 범위와 선택 국가에 맞춰 입력하세요.")
        return _execute_scan(context, {"countries": countries, "scope": scope,
                                       "symbols": symbols, "refresh": refresh})
    except (ValueError, RuntimeError, OSError, argparse.ArgumentTypeError) as exc:
        st.error(str(exc))
        return None


def _metrics(result):
    summary = result["summary"]
    columns = st.columns(3)
    for i, (key, label) in enumerate(METRICS.items()):
        columns[i % len(columns)].metric(label, f"{summary[key]:,}")
    populations = " · ".join(f"{key} {value:,}종목" for key, value in summary["rs_population"].items())
    sessions = " · ".join(f"{key} {value}" for key, value in summary["targets"].items())
    st.caption(f"{summary['mode'].upper()} · {sessions} · RS 표본 {populations} · {summary['updated_at'][:19]} KST")
    if summary["scope"] == "sample":
        st.info("시험 표본의 RS와 시장 참여율입니다. 매수 가능 신호를 생성하지 않습니다.")


def _show_scan_table(context, result, rows, output, page, *, allow_png=True):
    if not rows:
        st.info("표시할 종목이 없습니다.")
        return
    sort_key = SORT[st.selectbox("정렬", list(SORT), key=f"sort-{page}")]
    if sort_key:
        if sort_key == "pivot_distance":
            rows = sorted(rows, key=lambda row: (row[sort_key] is None, abs(row[sort_key] or 0)))
        else:
            ascending = sort_key == "dryup_ratio"
            rows = sorted(rows, key=lambda row: (row[sort_key] is None, (row[sort_key] or 0) * (1 if ascending else -1)))
    fields = ["ticker", "name", "exchange", "status", "score", "grade", "rs", "pivot", "pivot_distance",
              "dryup_ratio", "breakout_ratio", "actionable", "data_status"]
    st.dataframe(result_table(rows)[fields], hide_index=True, width="stretch", height=370, column_config={
        "ticker": "종목", "name": "종목명", "exchange": "시장", "status": "상태", "score": "점수",
        "grade": "등급", "rs": "RS 백분위", "pivot_distance": st.column_config.NumberColumn("Pivot 이격", format="percent"),
        "dryup_ratio": "Dry-up", "breakout_ratio": "돌파 거래량", "actionable": "매수 조건 충족",
        "data_status": "데이터",
    })
    labels = {row["symbol"]: f"{row['ticker']} · {row['name']} · {row['status']}" for row in rows}
    symbol = st.selectbox("종목 상세", list(labels), format_func=labels.get, key=f"detail-{page}")
    row = next(item for item in rows if item["symbol"] == symbol)
    st.caption(f"{row['source']} · 봉 기준일 {row['session']} · 수집 {row['fetched_at']}")
    st.write(row["status_reason"])
    if row["data_warnings"]:
        st.warning(" / ".join(row["data_warnings"]))
    tabs = st.tabs(["차트", "점수 및 VCP 근거", "위험 및 수량", "거래량"])
    with tabs[0]:
        period = st.radio("봉 유형", ["daily", "weekly"], horizontal=True,
                          format_func={"daily": "일봉", "weekly": "완료 주봉"}.get, key=f"bar-{page}")
        item = result["prices"].get(symbol)
        cache_key = f"saved-chart-{row['mode']}-{symbol}-{row['session']}"
        if item is None:
            item = st.session_state.get(cache_key)
        prefix = output / "charts" / f"{symbol}_{period}" if output else None
        if item is None and not (prefix and Path(f"{prefix}.html").is_file()):
            if st.button("기준일 가격 불러오기", key=f"load-{page}-{symbol}"):
                with st.spinner("가격 캐시와 공급원을 확인합니다."):
                    item = context.provider.fetch(
                        tracked_symbol(row), row["first_bar"], row["session"],
                    )
                if item.error:
                    st.warning(item.error)
                else:
                    st.session_state[cache_key] = item
        if item and not item.frame.empty:
            figure = make_chart(row, item.frame, result.get("config", context.config), period)
            st.plotly_chart(figure, width="stretch", config={"scrollZoom": True, "displaylogo": False})
            st.download_button("차트 HTML", figure.to_html(full_html=True), f"{symbol}_{period}.html", "text/html",
                               key=f"chart-html-{period}-{page}")
            if allow_png:
                if st.button("PNG 생성", key=f"chart-png-{period}-{page}"):
                    try:
                        st.session_state[f"png-{page}-{symbol}-{period}"] = figure.to_image(
                            format="png", width=1500, height=850,
                        )
                    except Exception as exc:
                        detail = str(exc).splitlines()
                        st.error(detail[0] if detail and detail[0] else "PNG 생성에 Chrome 또는 Chromium이 필요합니다.")
                png = st.session_state.get(f"png-{page}-{symbol}-{period}")
                if png:
                    st.download_button("차트 PNG", png, f"{symbol}_{period}.png", "image/png")
        elif prefix and Path(f"{prefix}.html").exists():
            st.components.v1.html(Path(f"{prefix}.html").read_text(encoding="utf-8"), height=735)
            _file_download(Path(f"{prefix}.html"), "차트 HTML", "text/html")
            _file_download(Path(f"{prefix}.png"), "차트 PNG", "image/png")
        else:
            st.caption("저장된 차트가 없는 종목은 기준일 가격을 불러와 표시할 수 있습니다.")
    with tabs[1]:
        score_rows = [{"항목": SCORES[key], "점수": score, "산출 근거": row["score_reasons"][key]}
                      for key, score in row["score_components"].items()]
        st.dataframe(score_rows, hide_index=True, width="stretch")
        if row["segments"]:
            st.dataframe(row["segments"], hide_index=True, width="stretch")
        if row.get("vcp_forming"):
            st.caption("별도로 탐지된 미확정 수축이 있습니다.")
        with st.expander("감도 비교 및 추세 조건"):
            st.write(row["vcp_rationale"])
            if row["vcp_alternatives"]:
                st.dataframe(row["vcp_alternatives"], hide_index=True)
            st.json(row["trend_checks"], expanded=False)
    with tabs[2]:
        st.write("갭과 유동성 부족으로 실제 손실이 계획 손실을 초과할 수 있습니다.")
        risk_labels = {
            "entry": "예상 진입가", "atr": "ATR", "atr_stop": "ATR 손절가", "max_loss_stop": "손실 한도 손절가",
            "structure_stop": "구조적 손절가", "stop": "최종 손절가", "loss_rate": "계획 손실률",
            "target_1r": "1R", "target_2r": "2R", "target_3r": "3R", "account_risk": "계좌 위험 한도",
            "quantity": "매수 가능 수량", "structure_risk": "구조적 위험률", "reason": "판정",
        }
        st.dataframe([{"항목": label, "값": str(row["risk"].get(key, "–"))} for key, label in risk_labels.items()],
                     hide_index=True, width="stretch")
    with tabs[3]:
        volume = row["volume"]
        st.dataframe([
            {"항목": "일봉 평균 거래량", "값": str(volume["averages"])},
            {"항목": "주봉 평균 거래량", "값": str(volume["weekly_averages"])},
            {"항목": "수축별 평균 거래량", "값": str(volume["contraction_averages"])},
            {"항목": "상승일 / 하락일 거래량", "값": str(volume["up_down_ratio"])},
            {"항목": "상승주 / 하락주 거래량", "값": str(volume["weekly_up_down_ratio"])},
            {"항목": "일봉 Dry-up", "값": f"{volume['dryup_ratio']} · {volume['dryup_rating']}"},
            {"항목": "주봉 Dry-up", "값": f"{volume['weekly_dryup_ratio']} · {volume['weekly_dryup_rating']}"},
            {"항목": "돌파 거래량", "값": f"{volume['breakout_ratio']} · {volume['breakout_rating']}"},
        ], hide_index=True, width="stretch")


def _watchlist(context):
    mode = context.config["mode"]
    include = st.checkbox("제외 종목도 표시")
    rows = read_watchlist(context.db, mode, include)
    if not rows:
        st.info("등록된 관심종목이 없습니다. 전체 시장 스캔에서 조건을 충족한 종목이 자동 등록됩니다.")
        return
    st.dataframe(pd.DataFrame(rows)[[key for key in WATCH_LABELS if key in rows[0]]],
                 hide_index=True, width="stretch", column_config=WATCH_LABELS)
    labels = {row["symbol"]: f"{row['ticker']} · {row['status']}" for row in rows}
    selected = st.selectbox("상태 및 Pivot 이력", list(labels), format_func=labels.get)
    history = pd.DataFrame(read_history(context.db, mode, selected))
    fields = ["session", "status", "score", "pivot", "contractions", "dryup", "reason"]
    st.dataframe(history.reindex(columns=fields), hide_index=True, width="stretch", column_config=WATCH_LABELS)


def _portfolio(context, result):
    today = pd.Timestamp.now(tz="Asia/Seoul").date()
    st.caption("직접 기록한 체결가로 수익률을 추적합니다. Tennis Ball Action은 설정에 정의한 자체 판정입니다.")
    with st.form("entry"):
        ticker = st.text_input("종목", placeholder="예  KOSPI:005930")
        cols = st.columns(4)
        entry_date = cols[0].date_input("매수일", value=today, max_value=today)
        price = cols[1].number_input("실제 매수가", min_value=0.01, value=100.0)
        shares = cols[2].number_input("수량", min_value=1, value=1, step=1)
        stop = cols[3].number_input("계획 손절가", min_value=0.01, value=90.0)
        if st.form_submit_button("매수 기록"):
            try:
                symbol = parse_symbol(ticker)
                candidate = next((row for row in (result or {}).get("rows", []) if row["symbol"] == symbol.key
                                  and row["session"] <= entry_date.isoformat()), {})
                add_position(context.db, symbol, entry_date, price, shares, stop, candidate.get("pivot"),
                             candidate.get("setup_id"))
                st.success("매수를 기록했습니다.")
            except (argparse.ArgumentTypeError, ValueError) as exc:
                st.error(str(exc))
    positions = read_positions(context.db)
    if not positions:
        return
    st.dataframe(positions, hide_index=True, width="stretch")
    open_positions = [row for row in positions if row["exit_date"] is None]
    if open_positions:
        by_id = {row["id"]: row for row in open_positions}
        with st.form("exit"):
            selected = st.selectbox("청산할 포지션", list(by_id),
                                    format_func=lambda key: f"{by_id[key]['ticker']} · {by_id[key]['entry_date']} · #{key}")
            exit_date = st.date_input("청산일", value=today, max_value=today)
            exit_price = st.number_input("실제 청산가", min_value=0.01, value=100.0)
            if st.form_submit_button("청산 기록"):
                try:
                    close_position(context.db, selected, exit_date, exit_price)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    if st.button("보유 성과 갱신", type="primary"):
        scan_rows = {row["symbol"]: row for row in (result or {}).get("rows", [])}
        reports = {}
        with st.spinner("매수 이후 일봉을 수집합니다."):
            for position in positions:
                symbol = tracked_symbol(position)
                end = country_session(symbol.country, position["exit_date"])
                item = context.provider.fetch(symbol, position["entry_date"], end)
                values = {"warning": item.error} if item.error else monitor_position(
                    position, item.frame, context.config, scan_rows.get(symbol.key),
                )
                reports[position["id"]] = {
                    "ticker": symbol.ticker, "source": item.source, "updated": item.fetched_at, **values,
                }
        st.session_state.position_reports = reports
    for key, report in st.session_state.get("position_reports", {}).items():
        with st.expander(f"{report['ticker']} · 거래 #{key}", expanded=True):
            st.caption(f"{report['source']} · 수집 {report['updated']}")
            if report.get("warning"):
                st.warning(report["warning"])
                continue
            labels = {
                "return": "수익률", "mfe": "최대 상승폭 (MFE)", "mae": "최대 하락폭 (MAE)",
                "up_days": "상승일", "down_days": "하락일", "up_down_days": "상승일 / 하락일",
                "up_down_volume": "상승일 / 하락일 거래량", "follow_through": "후속 매수세",
                "shallow_pullback": "얕은 눌림목", "pivot_supported": "Pivot 지지",
                "breakout_failed": "돌파 실패", "stop_hit": "손절 도달", "stop_hit_date": "손절 도달일",
                "add_allowed": "추가 매수 조건 충족", "as_of": "기준일",
            }
            values = []
            for field, label in labels.items():
                value = report.get(field)
                if field in {"return", "mfe", "mae"} and value is not None:
                    value = f"{value:.2%}"
                if isinstance(value, bool):
                    value = "예" if value else "아니요"
                values.append({"항목": label, "값": str(value) if value is not None else "–"})
            st.dataframe(values, hide_index=True, width="stretch")
            if report.get("tennis_ball"):
                st.caption("Tennis Ball Action 감지")
                st.dataframe([report["tennis_ball"]], hide_index=True)


def _market(result):
    for country, market in result["markets"].items():
        st.subheader(f"{country} · {REGIMES[market['regime']]}")
        if market["indices"]:
            st.dataframe(pd.DataFrame.from_dict(market["indices"], orient="index"), width="stretch")
        participation = market["breadth"]
        rate = "자료 부족" if participation is None else f"{participation:.1%}"
        cols = st.columns(3)
        cols[0].metric("SMA50 상회", rate)
        cols[1].metric("52주 신고가", market["new_highs"])
        cols[2].metric("52주 신저가", market["new_lows"])
        st.caption(f"시장 참여율 기준일 {market['breadth_session'] or '없음'} · 종목 {market['universe_count']:,}")
        outcomes = pd.DataFrame([{
            "성공": market["breakout_success"], "실패": market["breakout_failure"],
            "관찰 중": market["breakout_pending"], "성공률": market["breakout_success_rate"],
            "실패율": market["breakout_failure_rate"],
        }])
        st.dataframe(outcomes, hide_index=True, width="stretch", column_config={
            "성공률": st.column_config.NumberColumn(format="percent"),
            "실패율": st.column_config.NumberColumn(format="percent"),
        })


def _data_status(context, result, output):
    rows = result["rows"]
    st.caption("봉 기준일과 수집 시각은 공급자별로 다릅니다. 무료 공급원은 실시간 시세를 보장하지 않습니다.")
    fields = ["ticker", "exchange", "source", "session", "fetched_at", "data_status"]
    st.dataframe(result_table(rows)[fields], hide_index=True, width="stretch")
    warnings = [{"ticker": row["ticker"], "warnings": " / ".join(row["data_warnings"])}
                for row in rows if row["data_warnings"]]
    if warnings:
        st.dataframe(warnings, hide_index=True, width="stretch")
    if result["problems"]:
        st.dataframe(result["problems"], hide_index=True, width="stretch")
        if output is None:
            return
        _file_download(output / "failed_tickers.csv", "실패 목록 CSV", "text/csv")
        retry_keys = {row["symbol"] for row in result["problems"] if row.get("symbol")}
        params = st.session_state.get("scan_parameters")
        if params and retry_keys and st.button("수집 실패 종목 다시 요청"):
            try:
                same_session = all(country_session(country).date().isoformat() == session
                                   for country, session in result["summary"]["targets"].items())
                _execute_scan(context, {**params, "refresh": False}, retry_keys=retry_keys,
                              base_results=result["prices"] if same_session else None)
                st.rerun()
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(str(exc))


def _settings(context):
    st.caption("YAML의 추세, 수축, 거래량, 데이터, 손절, 계좌, 스케줄 설정을 수정할 수 있습니다.")
    with st.form("config"):
        raw = st.text_area("전략 YAML", yaml.safe_dump(context.config, allow_unicode=True, sort_keys=False), height=630)
        if st.form_submit_button("설정 저장", type="primary"):
            try:
                save_config(raw)
                st.success("config.local.yaml에 저장했습니다. 다음 실행에 적용됩니다.")
            except (ValueError, OSError, yaml.YAMLError) as exc:
                st.error(str(exc))
    st.write("RS는 국가별 분석 표본의 순위입니다. 63·126·189·252일 수익률에 40·20·20·20%를 부여합니다.")
    st.write("점수는 전략 기준에 따른 평가값입니다. 거래 성공률은 백테스트 결과에서 확인할 수 있습니다.")


def main():
    st.set_page_config(page_title="버니동동 스케너", page_icon="🐇", layout="wide")
    _log_config(ROOT)
    try:
        config = load_config()
    except (ValueError, OSError, yaml.YAMLError) as exc:
        st.error(f"설정 파일 오류 — {exc}")
        return
    cache = ROOT / "data"
    context = AppContext(config, ROOT, cache, Database(cache / "scanner.sqlite3"), DataProvider(config, cache))
    st.sidebar.header("버니동동 스케너")
    st.sidebar.caption("Bunny DongDong Scanner")
    page = st.sidebar.radio("메뉴", PAGES, label_visibility="collapsed")
    st.sidebar.caption("BUNNY STRICT" if config["mode"] == "strict" else "MINERVINI ORIGINAL")
    st.title(page)
    result, output = _last_scan(ROOT)
    if page == PAGES[0]:
        new = _scan_controls(context)
        if new:
            result, output = new
    if page == "관심종목":
        _watchlist(context)
    elif page == "보유종목 모니터링":
        _portfolio(context, result)
    elif page == "전략 설정":
        _settings(context)
    elif page == "백테스트":
        from scanner.backtest_view import render_backtest

        render_backtest(context)
    elif result is None:
        st.info("전체 시장 스캔에서 분석을 실행해 주세요.")
    elif page == "시장 환경":
        _market(result)
    elif page == "데이터 상태":
        _data_status(context, result, output)
    else:
        filters = {
            PAGES[0]: (lambda row: True, "all_candidates.csv"),
            PAGES[1]: (lambda row: row["status"] == "READY" and not row["stale"], "ready_to_breakout.csv"),
            PAGES[2]: (lambda row: row["status"] == "CONFIRMED" and not row["stale"]
                       and row.get("confirmed_date", row["breakout_date"]) == row["session"],
                       "confirmed_breakout.csv"),
        }
        select, filename = filters[page]
        if page == PAGES[0]:
            _metrics(result)
        _show_scan_table(context, result, [row for row in result["rows"] if select(row)], output, page)
        _file_download(output / filename, "결과 CSV", "text/csv")
        if page == PAGES[0]:
            _file_download(output / "vcp_watchlist.xlsx", "관심 후보 Excel",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


if __name__ == "__main__":
    main()

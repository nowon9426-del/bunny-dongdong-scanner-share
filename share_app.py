"""Read-only scanner entry point for a shared web deployment."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from app import AppContext, _data_status, _market, _metrics, _show_scan_table
from scanner.cli import parse_symbol
from scanner.data_provider import DataProvider
from scanner.exports import result_table
from scanner.pipeline import country_session, run_scan
from scanner.settings import DEFAULT_CONFIG, ROOT, load_config


MAX_SYMBOLS = 8
SCAN = "종목 스캔"
READY = "VCP 돌파 준비 종목"
BREAKOUT = "금일 돌파 종목"
MARKET = "시장 환경"
DATA = "데이터 상태"


@st.cache_resource
def _price_cache():
    return TemporaryDirectory(prefix="bunny-public-prices-")


@st.cache_data(ttl="15m", max_entries=16, show_spinner=False)
def _scan(symbols, config, sessions):
    directory = Path(_price_cache().name)
    return run_scan(
        config, directory, countries=tuple(sessions), symbols=symbols,
        session_limits=sessions,
    )


def _symbols(raw):
    tokens = dict.fromkeys(raw.upper().replace(",", " ").split())
    if not 1 <= len(tokens) <= MAX_SYMBOLS:
        raise ValueError(f"한 번에 1~{MAX_SYMBOLS}개 종목을 입력하세요.")
    parsed = {symbol.key: symbol for symbol in map(parse_symbol, tokens)}
    return tuple(sorted(parsed.values(), key=lambda symbol: (symbol.country, symbol.key)))


def main():
    st.set_page_config(page_title="버니동동 스케너", page_icon="🐇", layout="wide")
    config = load_config(DEFAULT_CONFIG)
    cache = Path(_price_cache().name)
    context = AppContext(config, ROOT, cache, None, DataProvider(config, cache))
    st.sidebar.header("버니동동 스케너")
    page = st.sidebar.radio("메뉴", [SCAN, READY, BREAKOUT, MARKET, DATA], label_visibility="collapsed")
    st.title(page)

    if page == SCAN:
        with st.form("shared_scan"):
            raw = st.text_input(
                f"종목 코드 (최대 {MAX_SYMBOLS}개)",
                value="NASDAQ:AAPL NYSE:IBM KOSPI:005930 KOSDAQ:247540",
                max_chars=256,
            )
            st.caption("입력한 종목의 일봉과 VCP를 분석합니다. RS는 선택 표본 기준입니다.")
            submit = st.form_submit_button("스캔 실행", type="primary")
        if submit:
            try:
                symbols = _symbols(raw)
                sessions = {country: country_session(country)
                            for country in dict.fromkeys(symbol.country for symbol in symbols)}
                with st.spinner("가격 데이터를 수집하고 있습니다."):
                    st.session_state.shared_result = _scan(symbols, config, sessions)
            except (argparse.ArgumentTypeError, ValueError) as exc:
                st.error(str(exc))
            except (OSError, RuntimeError):
                st.error("데이터 공급원에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.")

    result = st.session_state.get("shared_result")
    if result is None:
        if page != SCAN:
            st.info("종목 스캔에서 분석을 실행해 주세요.")
        return
    if page == MARKET:
        _market(result)
        return
    if page == DATA:
        _data_status(context, result, None)
        return
    rows = result["rows"]
    if page == SCAN:
        _metrics(result)
    elif page == READY:
        rows = [row for row in rows if row["status"] == "READY" and not row["stale"]]
    else:
        rows = [row for row in rows if row["status"] == "CONFIRMED" and not row["stale"]
                and row["confirmed_date"] == row["session"]]
    _show_scan_table(context, result, rows, None, page, allow_png=False)
    if rows:
        st.download_button(
            "결과 CSV", result_table(rows, details=True).to_csv(index=False).encode("utf-8-sig"),
            "scan.csv", "text/csv",
        )


if __name__ == "__main__":
    main()

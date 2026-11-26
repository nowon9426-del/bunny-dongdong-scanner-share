"""Command-line scanning and a close-aware weekly/daily runner."""

import argparse
import logging
import re
from pathlib import Path
from time import sleep

import pandas as pd

from .calendar import is_week_end, latest_closed_session, week_end_sessions
from .database import Database
from .exports import export_scan, report_directory
from .pipeline import LocalCsvProvider, iso_day, run_scan
from .settings import ROOT, load_config
from .universe import Symbol


log = logging.getLogger(__name__)
COUNTRIES = ("KR", "US")
KOREAN_EXCHANGES = {"KOSPI", "KOSDAQ"}
US_EXCHANGES = {"NASDAQ", "NYSE", "AMEX", "US"}


def parse_symbol(text):
    value = text.strip().upper()
    exchange, sep, ticker = value.partition(":")
    if not sep:
        ticker = value
        if value.endswith((".KS", ".KQ")):
            ticker = value[:-3]
            exchange = "KOSPI" if value.endswith(".KS") else "KOSDAQ"
        else:
            exchange = "KOSPI" if re.fullmatch(r"[0-9]{6}", ticker) else "US"
    if exchange in KOREAN_EXCHANGES and re.fullmatch(r"[0-9A-Z]{6}", ticker):
        return Symbol(ticker, ticker, "KR", exchange)
    if exchange in US_EXCHANGES and re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,12}", ticker):
        return Symbol(ticker, ticker, "US", exchange)
    raise argparse.ArgumentTypeError(f"지원하는 거래소 또는 종목 형식이 아닙니다: {text}")


def _log_config(root):
    directory = root / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(directory / "scanner.log", encoding="utf-8")],
    )


def _claim_run(db, key, now):
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        complete = conn.execute(
            "SELECT 1 FROM schedule WHERE mode=? AND country=? AND session=?", key,
        ).fetchone()
        if complete:
            return False
        conn.execute("DELETE FROM schedule_claims WHERE expires_at<=?", (now.isoformat(),))
        claimed = conn.execute(
            "INSERT OR IGNORE INTO schedule_claims VALUES (?, ?, ?, ?)",
            (*key, (now + pd.Timedelta(hours=12)).isoformat()),
        )
        return claimed.rowcount == 1


def schedule_once(config, root, db, countries, *, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    delay = pd.Timedelta(minutes=config["schedule"]["data_delay_minutes"])
    local_day = now.tz_convert("Asia/Seoul").date().isoformat()
    for country in countries:
        latest = latest_closed_session(country, now - delay)
        closed_weeks = week_end_sessions(country, latest - pd.Timedelta(days=7), latest)
        due = [closed_weeks[-1], latest] if len(closed_weeks) and closed_weeks[-1] < latest else [latest]
        for session in due:
            day = iso_day(session)
            mode = config["mode"]
            scope = "full" if is_week_end(country, session) else config["schedule"]["weekday_mode"]
            key = (mode, country, day)
            if not _claim_run(db, key, pd.Timestamp.now(tz="UTC")):
                continue
            complete = False
            try:
                result = run_scan(
                    config, root / "data", countries=(country,), scope=scope, db=db,
                    session_limits={country: session},
                )
                folder = f"scheduled_{country}" if session == latest else f"scheduled_{country}_{day}"
                export_scan(result, root / "results" / local_day / folder, config)
                complete = bool(any(row["session"] == day and not row["stale"] for row in result["rows"]) or (
                    scope == "watchlist" and result["summary"]["listed"] == 0
                ))
                log.info("%s %s %s %s", country, day, scope, result["summary"])
            finally:
                with db.connect() as conn:
                    if complete:
                        conn.execute("INSERT OR IGNORE INTO schedule VALUES (?, ?, ?, ?)", (*key, scope))
                    conn.execute("DELETE FROM schedule_claims WHERE mode=? AND country=? AND session=?", key)


def main(argv=None):
    parser = argparse.ArgumentParser(description="버니동동 스케너")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT, help="data/results/logs 저장 위치")
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="스캔하고 결과 파일 저장")
    scan.add_argument("--countries", nargs="+", choices=COUNTRIES)
    scan.add_argument("--symbols", nargs="+", type=parse_symbol, help="예: NASDAQ:AAPL KOSPI:005930")
    scan.add_argument("--offline-csv", type=Path, help="명시한 종목의 기존 OHLCV 폴더")
    scan.add_argument("--as-of", type=pd.Timestamp)
    scan.add_argument("--watchlist", action="store_true")
    scan.add_argument("--mode", choices=("strict", "original"))
    scan.add_argument("--refresh", action="store_true")
    scan.add_argument("--no-png", action="store_true")
    scan.add_argument("--no-charts", action="store_true")
    start = sub.add_parser("schedule", help="거래소 마감을 기준으로 전체 스캔 또는 관심종목 갱신")
    start.add_argument("--countries", nargs="+", choices=COUNTRIES, default=COUNTRIES)
    start.add_argument("--loop", action="store_true", help="프로세스가 켜진 동안 5분마다 확인")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    _log_config(root)
    cfg = load_config(args.config)
    db = Database(root / "data" / "scanner.sqlite3")
    if args.command == "schedule":
        try:
            while True:
                try:
                    schedule_once(cfg, root, db, args.countries)
                except (OSError, RuntimeError, ValueError):
                    if not args.loop:
                        raise
                    log.exception("예약 스캔 실패. 5분 뒤 재시도합니다.")
                if not args.loop:
                    return 0
                sleep(300)
        except KeyboardInterrupt:
            return 0
    if args.offline_csv and not args.symbols:
        scan.error("--offline-csv에는 --symbols가 필요합니다.")
    if args.watchlist and (args.symbols or args.as_of is not None):
        scan.error("--watchlist는 현재 등록 종목 갱신 전용입니다.")
    if args.no_png:
        cfg["output"]["chart_png"] = False
    if args.no_charts:
        cfg["output"]["chart_limit"] = 0
    scope = "watchlist" if args.watchlist else "full"
    countries = args.countries or tuple(dict.fromkeys(symbol.country for symbol in args.symbols or ())) or COUNTRIES
    provider = LocalCsvProvider(args.offline_csv) if args.offline_csv else None
    result = run_scan(
        cfg, root / "data", countries=countries, scope=scope, mode=args.mode,
        db=db, symbols=args.symbols, as_of=args.as_of, provider=provider, refresh=args.refresh,
        progress=lambda country, total, success: log.info("%s 수집 %s/%s", country, success, total),
    )
    day = iso_day(args.as_of) if args.as_of is not None else pd.Timestamp.now(tz="Asia/Seoul").date().isoformat()
    output = report_directory(root / "results", day, result["summary"]["scope"], args.as_of is not None)
    export_scan(result, output, cfg)
    log.info("%s %s", output, result["summary"])
    return int(result["summary"]["data_success"] == 0 and scope != "watchlist")


if __name__ == "__main__":
    raise SystemExit(main())

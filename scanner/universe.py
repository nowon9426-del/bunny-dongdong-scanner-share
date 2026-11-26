from __future__ import annotations

import io
import json
import logging
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import pandas as pd
import requests

from .calendar import latest_closed_session, sessions


logger = logging.getLogger(__name__)
_EXCHANGES = {"US": {"NASDAQ", "NYSE", "AMEX"}, "KR": {"KOSPI", "KOSDAQ"}}
_NASDAQ_TRADER = "https://www.nasdaqtrader.com/dynamic/SymDir"
_KRX_SNAPSHOTS = "https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing/krx"
_US_OTHER = {"N": "NYSE", "A": "AMEX"}
_KR_MARKETS = {"STK": "KOSPI", "KSQ": "KOSDAQ", "KOSPI": "KOSPI", "KOSDAQ": "KOSDAQ"}


@dataclass(frozen=True)
class Symbol:
    ticker: str
    name: str
    country: str
    exchange: str
    provider_symbol: str = ""
    security_type: str = "COMMON"
    suspended: bool = False
    listing_source: str = ""
    listing_updated_at: str = ""
    listing_warning: str = ""

    @property
    def key(self) -> str:
        if self.provider_symbol:
            return self.provider_symbol
        if self.country == "KR" and self.exchange in _EXCHANGES["KR"]:
            suffix = ".KS" if self.exchange == "KOSPI" else ".KQ"
            return f"{self.ticker}{suffix}"
        return self.ticker.replace(".", "-").replace("$", "-P")


def _us_kind(name: str, etf: bool) -> str:
    if re.search(r"\b(?:ETN|EXCHANGE[ -]TRADED NOTES?)\b", name):
        return "ETN"
    if etf or re.search(r"\bETF\b", name):
        return "ETF"
    patterns = {
        "PREFERRED": r"\b(?:PREFERRED(?:\s+STOCK|\s+SHARES?|\s+SECURITIES)?\s*$|PREFERENCE SHARES?|PREFERRED STOCK|PREFERRED SHARES?|PREFERRED SECURITIES|PREFERRED,|PFD)\b",
        "WARRANT": r"\bWARRANTS?\b",
        "RIGHT": r"(?:\bRIGHTS\s*(?:$|,|\s+TO PURCHASE)|[-–]\s*RIGHTS\b)",
        "UNIT": r"\b(?:COMMON UNITS|UNITS?(?:\s*,|\s*$|\s+CONSISTING|\s+REPRESENTING))\b",
        "SPAC": r"\b(?:ACQUISITION\s+(?:CORP|COMPANY|LTD|INC)|SPAC|BLANK CHECK)\b",
        "ADR": r"\b(?:AMERICAN DEPOSIT[AO]RY|ADS|ADR)\b",
        "FUND": r"\b(?:CLOSED[ -]END FUND|INCOME FUND|MUNICIPAL FUND|OPPORTUNITIES FUND|MUNICIPAL INCOME|MANAGED DURATION|CEF)\b",
        "DEBT": r"\b(?:NOTES DUE|BONDS DUE|DEBENTURES)\b",
    }
    for kind, pattern in patterns.items():
        if re.search(pattern, name):
            return kind
    return "COMMON"


def parse_us_listing(payload: str, nasdaq: bool) -> list[Symbol]:
    listing = pd.read_csv(io.StringIO(payload), sep="|", dtype=str, keep_default_na=False)
    ticker_column = "Symbol" if nasdaq else "ACT Symbol"
    required = {ticker_column, "Security Name", "ETF", "Test Issue"}
    if not nasdaq:
        required.add("Exchange")
    if not required.issubset(listing.columns):
        raise ValueError("Nasdaq Trader 목록 열이 올바르지 않습니다.")
    symbols = []
    for row in listing.to_dict("records"):
        ticker = row[ticker_column].strip().upper()
        exchange = "NASDAQ" if nasdaq else _US_OTHER.get(row["Exchange"].strip())
        if not exchange or row["Test Issue"] != "N" or not re.fullmatch(r"[A-Z0-9.$^-]+", ticker):
            continue
        name = row["Security Name"].strip()
        kind = _us_kind(name.upper(), row["ETF"] == "Y")
        if kind == "COMMON" and "$" in ticker:
            kind = "PREFERRED"
        symbols.append(Symbol(ticker, name, "US", exchange, security_type=kind, listing_source="Nasdaq Trader"))
    return symbols


def _active_halts(payload: str) -> set[str]:
    halted = set()
    for item in ElementTree.fromstring(payload).findall(".//item"):
        fields = {part.tag.rsplit("}", 1)[-1].upper(): (part.text or "").strip() for part in item}
        ticker = fields.get("ISSUESYMBOL")
        resume = fields.get("RESUMPTIONTRADETIME")
        if ticker and not resume:
            halted.add(ticker.upper().replace(" ", "."))
    return halted


def _active_halts_table(payload: str) -> set[str]:
    columns = {"Issue Symbol", "Resumption Date", "Resumption Trade Time"}
    for table in pd.read_html(io.StringIO(payload), match="Issue Symbol", keep_default_na=False, flavor="lxml"):
        if columns <= set(table.columns):
            resumption = pd.to_datetime(
                table["Resumption Date"].astype(str).str.strip() + " "
                + table["Resumption Trade Time"].astype(str).str.strip(),
                format="mixed", errors="coerce",
            )
            time_missing = table["Resumption Trade Time"].astype(str).str.strip().eq("")
            now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
            active = table.loc[time_missing | resumption.isna() | resumption.gt(now), "Issue Symbol"]
            return {str(ticker).strip().upper().replace(" ", ".") for ticker in active if str(ticker).strip()}
    raise ValueError("Nasdaq 거래정지 표 구조가 변경되었습니다.")


def _download(url: str, timeout: float) -> str:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


def _load_us(timeout: float) -> list[Symbol]:
    symbols = parse_us_listing(_download(f"{_NASDAQ_TRADER}/nasdaqlisted.txt", timeout), nasdaq=True)
    symbols += parse_us_listing(_download(f"{_NASDAQ_TRADER}/otherlisted.txt", timeout), nasdaq=False)
    if {symbol.exchange for symbol in symbols} != _EXCHANGES["US"]:
        raise ValueError("미국 거래소 목록에서 누락된 시장이 있습니다.")
    try:
        halted = _active_halts_table(_download("https://www.nasdaqtrader.com/Trader.aspx?id=TradeHalts", timeout))
    except (requests.RequestException, ValueError) as table_error:
        try:
            halted = _active_halts(_download("https://www.nasdaqtrader.com/rss.aspx?feed=tradehalts", timeout))
        except (requests.RequestException, ElementTree.ParseError) as exc:
            logger.warning("미국 거래정지 목록을 확인할 수 없습니다. 표 (%s) / RSS (%s)", table_error, exc)
            return [replace(symbol, listing_warning="미국 거래정지 목록 확인 불가") for symbol in symbols]
    return [replace(symbol, suspended=symbol.ticker in halted) for symbol in symbols]


def parse_kr_listing(frame: pd.DataFrame) -> list[Symbol]:
    if not {"Code", "Name"}.issubset(frame.columns) or not ({"Market", "MarketId"} & set(frame.columns)):
        raise ValueError("KRX 목록 열이 올바르지 않습니다.")
    symbols = []
    for row in frame.to_dict("records"):
        exchange = _KR_MARKETS.get(str(row.get("MarketId", "")).upper()) or _KR_MARKETS.get(str(row.get("Market", "")).upper())
        ticker = str(row["Code"]).strip().upper().zfill(6)
        if not exchange or not re.fullmatch(r"[A-Z0-9]{6}", ticker) or not any(char.isdigit() for char in ticker):
            continue
        name = str(row["Name"]).strip()
        if re.search(r"스팩|기업인수목적", name):
            kind = "SPAC"
        elif name.endswith("우선주") or (ticker[-1] != "0" and re.search(r"우(?:B|C)?$", name, re.IGNORECASE)):
            kind = "PREFERRED"
        elif re.search(r"\bETN\b", name, re.IGNORECASE):
            kind = "ETN"
        elif re.search(r"\bETF\b", name, re.IGNORECASE):
            kind = "ETF"
        elif re.search(r"\bELW\b|주식워런트", name, re.IGNORECASE):
            kind = "WARRANT"
        else:
            kind = "COMMON"
        volume = pd.to_numeric(str(row.get("Volume", "")).replace(",", ""), errors="coerce")
        suspended = volume == 0 or "거래정지" in str(row.get("Dept", ""))
        symbols.append(Symbol(ticker, name, "KR", exchange, security_type=kind, suspended=bool(suspended), listing_source="FinanceDataReader / KRX"))
    return symbols


def _load_kr(timeout: float, security_types: set[str]) -> list[Symbol]:
    # These are the dated KRX snapshots used by FinanceDataReader's StockListing.
    # Request directly to apply an explicit network timeout and keep the snapshot date.
    latest = latest_closed_session("KR")
    recent = sessions("KR", latest - pd.Timedelta(days=10), latest)[-4:]
    symbols = []
    for session in reversed(recent):
        response = requests.get(f"{_KRX_SNAPSHOTS}/{session.date()}.csv", timeout=timeout)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        snapshot = pd.read_csv(io.BytesIO(response.content), dtype={"Code": str}, encoding="utf-8-sig")
        parsed = parse_kr_listing(snapshot)
        if {symbol.exchange for symbol in parsed} != _EXCHANGES["KR"]:
            raise ValueError("한국 거래소 목록에서 누락된 시장이 있습니다.")
        warning = f"최신 KRX 상장 목록 대기 중. {session.date()} 목록 사용" if session < latest else ""
        symbols = [replace(symbol, listing_updated_at=session.date().isoformat(), listing_warning=warning) for symbol in parsed]
        break
    if not symbols:
        raise ValueError("최근 4거래일의 KRX 상장 목록이 없습니다.")
    if "ETF" in security_types:
        # The same bounded NAVER endpoint powers FinanceDataReader's ETF/KR listing.
        response = requests.get("https://finance.naver.com/api/sise/etfItemList.nhn", timeout=timeout)
        response.raise_for_status()
        for row in response.json()["result"]["etfItemList"]:
            ticker = str(row["itemcode"]).zfill(6)
            symbols.append(Symbol(ticker, row["itemname"], "KR", "KOSPI", security_type="ETF", listing_source="NAVER"))
    return symbols


def load_universe(countries: Iterable[str] | str, config: Mapping, cache_dir: str | Path, *, refresh: bool = False) -> list[Symbol]:
    wanted_countries = [countries] if isinstance(countries, str) else list(countries)
    filters = config.get("universe", {})
    data = config.get("data", {})
    wanted_exchanges = {str(item).upper() for item in filters.get("exchanges", set().union(*_EXCHANGES.values()))}
    wanted_types = {str(item).upper() for item in filters.get("include_security_types", ["COMMON"])}
    root = Path(cache_dir) / "universe"
    root.mkdir(exist_ok=True, parents=True)
    result: dict[str, Symbol] = {}
    for country in dict.fromkeys(wanted_countries):
        country = country.upper()
        if not _EXCHANGES[country] & wanted_exchanges:
            continue
        # Korean ETF data uses an extra source and therefore a separate cache.
        etf_suffix = "-with-etfs" if country == "KR" and "ETF" in wanted_types else ""
        path = root / f"{country}{etf_suffix}.json"
        symbols = _load_cached_market(country, path, data, wanted_types, refresh)
        for symbol in symbols:
            if symbol.exchange in wanted_exchanges and symbol.security_type in wanted_types:
                if filters.get("include_suspended", False) or not symbol.suspended:
                    result[symbol.key] = symbol
    return sorted(result.values(), key=lambda x: (x.country, x.exchange, x.ticker))


def _load_cached_market(country: str, path: Path, config: Mapping, wanted_types: set[str], refresh: bool) -> list[Symbol]:
    cached = []
    try:
        cached = [Symbol(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
        age_seconds = time.time() - path.stat().st_mtime
        if cached and not refresh and age_seconds < float(config.get("universe_cache_hours", 24)) * 3600:
            return cached
    except (OSError, ValueError, TypeError):
        pass
    error = None
    for attempt in range(int(config.get("retries", 2)) + 1):
        try:
            timeout = float(config.get("request_timeout", 15))
            symbols = _load_us(timeout) if country == "US" else _load_kr(timeout, wanted_types)
            if not symbols:
                raise ValueError("빈 종목 목록")
            updated = pd.Timestamp.now(tz="UTC").isoformat()
            symbols = [replace(symbol, listing_updated_at=symbol.listing_updated_at or updated) for symbol in symbols]
            temporary = path.with_name(f"{path.stem}-{uuid4().hex}.tmp")
            try:
                temporary.write_text(json.dumps([asdict(symbol) for symbol in symbols], ensure_ascii=False), encoding="utf-8")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            return symbols
        except Exception as exc:
            error = exc
            if attempt < int(config.get("retries", 2)):
                time.sleep(min(2 ** attempt, 8))
    if cached:
        logger.warning("%s 거래소 목록 갱신 실패. 캐시를 사용합니다. %s", country, error)
        return [replace(symbol, listing_warning=f"상장 목록 갱신 실패. 캐시 사용 ({symbol.listing_updated_at})") for symbol in cached]
    raise RuntimeError(f"{country} 상장 목록을 가져올 수 없습니다. {error}") from error

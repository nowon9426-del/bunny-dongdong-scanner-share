from __future__ import annotations

import hashlib
import io
import json
import logging
import time
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests

from .calendar import exchange_calendar, latest_closed_session, sessions
from .universe import Symbol


logger = logging.getLogger(__name__)
OHLCV = ("open", "high", "low", "close", "volume")
_PRICE = list(OHLCV[:4])
_YAHOO = "Yahoo Finance / yfinance"
_NAVER = "NAVER"
_METADATA = b"bunny_scanner_price_v1"


@dataclass(frozen=True)
class DataResult:
    symbol: Symbol
    frame: pd.DataFrame
    source: str
    fetched_at: str
    warnings: tuple[str, ...] = ()
    error: str | None = None

    @property
    def verified_raw(self) -> bool:
        return all(f"raw_{column}" in self.frame for column in OHLCV)


@dataclass(frozen=True)
class _PriceRecord:
    frame: pd.DataFrame
    source: str
    fetched_at: str
    requested_start: pd.Timestamp
    warnings: tuple[str, ...]


def normalize_ohlcv(raw: pd.DataFrame, *, yahoo_actions: bool = False, suspicious_gap: float = 0.40) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Validate daily bars without synthesizing data for invalid or missing sessions."""
    if raw.empty:
        raise ValueError("OHLCV가 비어 있습니다.")
    frame = raw.copy()
    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]
    if not set(OHLCV).issubset(frame.columns):
        missing = sorted(set(OHLCV) - set(frame.columns))
        raise ValueError(f"OHLCV 필수 열 누락 ({', '.join(missing)})")
    dates = frame.pop("date") if "date" in frame else frame.index
    if isinstance(dates, pd.RangeIndex):
        raise ValueError("거래일 인덱스가 없습니다.")
    frame.index = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce")).tz_localize(None).as_unit("ns").normalize()
    frame.index.name = "date"
    warnings = []
    if frame.index.hasnans:
        warnings.append(f"날짜 누락 또는 오류 {int(frame.index.isna().sum())}개 행 제외")
        frame = frame.loc[frame.index.notna()]
    duplicate = frame.index.duplicated(keep="last")
    if duplicate.any():
        warnings.append(f"중복 거래일 {int(duplicate.sum())}개 행 제외")
    frame = frame.loc[~duplicate].sort_index()
    # In batch responses Yahoo pads each ticker with all other tickers' session dates.
    # Omitting padding here avoids marking pre-listing dates as missing price rows.
    frame = frame.dropna(how="all", subset=list(OHLCV))
    result = frame.loc[:, list(OHLCV)].apply(pd.to_numeric, errors="coerce").astype(float)
    if yahoo_actions and "stock_splits" in frame:
        splits = pd.to_numeric(frame["stock_splits"], errors="coerce")
        if splits.lt(0).any() or np.isinf(splits).any():
            warnings.append("유효하지 않은 분할 비율로 체결 가격 복원 불가")
        else:
            splits = splits.fillna(0.0).replace(0.0, 1.0)
            future_factor = splits.iloc[::-1].cumprod().iloc[::-1].shift(-1, fill_value=1.0)
            if np.isfinite(future_factor).all() and future_factor.gt(0).all():
                result["split_ratio"] = splits
                result["split_factor"] = future_factor
                for column in _PRICE:
                    result[f"raw_{column}"] = result[column] * future_factor
                result["raw_volume"] = result["volume"] / future_factor
            else:
                warnings.append("누적 분할 비율 오류로 체결 가격 복원 불가")
    elif yahoo_actions:
        warnings.append("분할 이력 열 누락으로 체결 가격 복원 불가")
    values = result.loc[:, list(OHLCV)]
    valid = np.isfinite(values).all(axis=1) & (values[_PRICE] > 0).all(axis=1) & (values["volume"] >= 0)
    valid &= values["high"] >= values[["open", "low", "close"]].max(axis=1)
    valid &= values["low"] <= values[["open", "high", "close"]].min(axis=1)
    if not valid.all():
        warnings.append(f"하나 이상의 OHLCV 값이 누락되거나 유효하지 않은 {int((~valid).sum())}개 행 제외")
    result = result.loc[valid]
    if result.empty:
        raise ValueError("유효한 OHLCV 행이 없습니다.")
    gaps = result["close"].pct_change().abs().gt(suspicious_gap)
    if gaps.any():
        warnings.append(f"비정상 급변 가능성이 있는 수정 종가 {int(gaps.sum())}건 확인 필요")
    return result, tuple(warnings)


class DataProvider:
    def __init__(self, config: Mapping, cache_dir: str | Path):
        self.config = config.get("data", config)
        self.cache_dir = Path(cache_dir) / "prices"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.retries = max(0, int(self.config.get("retries", 2)))
        self.request_timeout = float(self.config.get("request_timeout", 15))
        self.workers = max(1, int(self.config.get("workers", 6)))
        self.batch_size = max(1, int(self.config.get("batch_size", 40)))

    def fetch(self, symbol: Symbol, start, end, *, refresh: bool = False) -> DataResult:
        return self.fetch_many([symbol], start, end, refresh=refresh)[symbol.key]

    def fetch_many(self, symbols: Iterable[Symbol], start, end, *, refresh: bool = False) -> dict[str, DataResult]:
        start, end = (pd.Timestamp(value).tz_localize(None).normalize() for value in (start, end))
        if pd.isna(start) or pd.isna(end) or start > end:
            raise ValueError("가격 요청 기간이 올바르지 않습니다.")
        symbols = list({symbol.key: symbol for symbol in symbols}.values())
        results = {}
        for country in dict.fromkeys(symbol.country for symbol in symbols):
            closed = latest_closed_session(country)
            calendar = exchange_calendar(country)
            until = min(end, closed)
            until = pd.Timestamp(calendar.date_to_session(until, direction="previous")).tz_localize(None)
            batch_end = pd.Timestamp.now(tz=calendar.tz).tz_localize(None).normalize() + pd.Timedelta(days=1)
            pending = []
            for symbol in (item for item in symbols if item.country == country):
                if until < start:
                    results[symbol.key] = self._error(symbol, "요청 기간에 마감된 거래일이 없습니다.")
                    continue
                cached = self._read_cache(symbol)
                if not refresh and cached and self._fresh_cover(cached, start, until):
                    results[symbol.key] = self._build_result(symbol, cached, start, until)
                else:
                    pending.append((symbol, cached))
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                for offset in range(0, len(pending), self.batch_size):
                    batch = pending[offset : offset + self.batch_size]
                    requested_start = min([start, *(cache.requested_start for _, cache in batch if cache)])
                    records = self._bulk_yahoo([symbol for symbol, _ in batch], requested_start, batch_end)
                    futures = {
                        symbol.key: pool.submit(self._complete, symbol, cache, records.get(symbol.key), requested_start, start, until, batch_end)
                        for symbol, cache in batch
                    }
                    results.update((key, future.result()) for key, future in futures.items())
        return results

    def _path(self, symbol: Symbol) -> Path:
        identity = f"{symbol.country}:{symbol.key}"
        digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
        return self.cache_dir / f"{symbol.country}-{digest}.parquet"

    def _read_cache(self, symbol: Symbol) -> _PriceRecord | None:
        import pyarrow.parquet as parquet

        path = self._path(symbol)
        if not path.is_file():
            return None
        try:
            table = parquet.read_table(path)
            meta = json.loads(table.schema.metadata[_METADATA])
            frame = table.to_pandas()
            return _PriceRecord(frame, meta["source"], meta["fetched_at"], pd.Timestamp(meta["requested_start"]), tuple(meta["warnings"]))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("%s Parquet 캐시 읽기 실패. %s", symbol.key, exc)
            return None

    def _write_cache(self, symbol: Symbol, record: _PriceRecord) -> None:
        import pyarrow as arrow
        import pyarrow.parquet as parquet

        path = self._path(symbol)
        temporary = path.with_name(f"{path.stem}-{uuid4().hex}.tmp")
        try:
            table = arrow.Table.from_pandas(record.frame, preserve_index=True)
            meta = {
                "source": record.source,
                "fetched_at": record.fetched_at,
                "requested_start": record.requested_start.date().isoformat(),
                "warnings": record.warnings,
            }
            table = table.replace_schema_metadata({**(table.schema.metadata or {}), _METADATA: json.dumps(meta).encode()})
            parquet.write_table(table, temporary)
            temporary.replace(path)
        except (OSError, ValueError) as exc:
            logger.warning("%s Parquet 캐시 쓰기 실패. %s", symbol.key, exc)
        finally:
            temporary.unlink(missing_ok=True)

    def _fresh_cover(self, record: _PriceRecord, start: pd.Timestamp, end: pd.Timestamp) -> bool:
        age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(record.fetched_at)
        return (
            not record.frame.empty
            and record.requested_start <= start
            and record.frame.index[-1] >= end
            and age < pd.Timedelta(hours=float(self.config.get("cache_hours", 12)))
        )

    def _record(self, raw, start, source) -> _PriceRecord:
        frame, warnings = normalize_ohlcv(raw, yahoo_actions=source == _YAHOO, suspicious_gap=float(self.config.get("suspicious_gap", 0.40)))
        if source == _NAVER:
            warnings += ("대체 공급원 NAVER 사용. 분할 및 체결 가격 복원 불가",)
        return _PriceRecord(frame, source, pd.Timestamp.now(tz="UTC").isoformat(), start, warnings)

    def _bulk_yahoo(self, symbols: list[Symbol], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, _PriceRecord]:
        if len(symbols) < 2:
            return {}
        import yfinance as yf

        try:
            frame = yf.download(
                [symbol.key for symbol in symbols], start=str(start.date()), end=str(end.date()),
                interval="1d", actions=True, auto_adjust=False, keepna=True, repair=False,
                group_by="ticker", progress=False, threads=self.workers, timeout=self.request_timeout,
            )
        except Exception as exc:
            logger.warning("Yahoo 배치 수집 실패. 개별 재시도합니다. %s", exc)
            return {}
        result = {}
        for symbol in symbols:
            try:
                result[symbol.key] = self._record(frame[symbol.key], start, _YAHOO)
            except (KeyError, ValueError):
                continue
        return result

    def _single_yahoo(self, symbol: Symbol, start: pd.Timestamp, end: pd.Timestamp) -> _PriceRecord:
        import yfinance as yf

        raw = yf.Ticker(symbol.key).history(
            start=str(start.date()), end=str(end.date()), interval="1d", actions=True,
            auto_adjust=False, keepna=True, repair=False, timeout=self.request_timeout, raise_errors=True,
        )
        return self._record(raw, start, _YAHOO)

    def _complete(self, symbol, cached, record, requested_start, start, until, batch_end) -> DataResult:
        error = None
        if record is None or record.frame.index[-1] < until:
            for attempt in range(self.retries + 1):
                try:
                    candidate = self._single_yahoo(symbol, requested_start, batch_end)
                    if record is None or candidate.frame.index[-1] >= record.frame.index[-1]:
                        record = candidate
                    break
                except Exception as exc:
                    error = exc
                    if attempt < self.retries:
                        time.sleep(min(2 ** attempt, 8))
        if record is None and symbol.country == "KR" and self.config.get("fallback_kr", True):
            try:
                raw = self._naver(symbol, requested_start, until)
                record = self._record(raw, requested_start, _NAVER)
            except Exception as exc:
                error = f"Yahoo: {error} / NAVER: {exc}"
        if cached is not None and (record is None or cached.frame.index[-1] > record.frame.index[-1]):
            return self._build_result(symbol, cached, start, until, ("원격 가격 갱신 실패. 캐시 사용",))
        if record is None:
            return self._error(symbol, f"일봉 수집 실패. 상장폐지, 거래정지 또는 공급원 오류 가능 ({error})")
        if cached is None or record.source == cached.source or record.source == _YAHOO:
            self._write_cache(symbol, record)
        return self._build_result(symbol, record, start, until)

    def _build_result(self, symbol, record, start, end, extra=()) -> DataResult:
        frame = record.frame.loc[start:end].copy()
        if frame.empty:
            return self._error(symbol, "요청 기간에 유효한 일봉이 없습니다.", record.source, record.fetched_at)
        schedule = sessions(symbol.country, frame.index[0], end)
        stock_sessions = frame.index.intersection(schedule)
        non_sessions = len(frame) - len(stock_sessions)
        warnings = list(record.warnings + extra)
        if symbol.listing_warning:
            warnings.append(symbol.listing_warning)
        if non_sessions:
            warnings.append(f"거래소 달력상 휴장일 또는 비거래일 데이터 {non_sessions}건 제외")
            frame = frame.loc[stock_sessions]
        if frame.empty:
            return self._error(symbol, "거래소 달력과 일치하는 일봉이 없습니다.", record.source, record.fetched_at)
        if "split_factor" in frame:
            factor = frame["split_factor"].iloc[-1]
            frame.loc[:, _PRICE] = frame.loc[:, _PRICE] * factor
            frame["volume"] = frame["volume"] / factor
            frame["split_factor"] = frame["split_factor"] / factor
            frame.attrs["raw_prices"] = "reconstructed_yahoo_splits"
        if record.requested_start > start:
            warnings.append(f"캐시 조회 시작일은 {record.requested_start.date()}입니다.")
        if frame.index[-1] < end:
            warnings.append(f"최신 거래일 {end.date()} 데이터 미수신. 마지막 일봉 {frame.index[-1].date()}")
        missing = len(schedule[(schedule >= frame.index[0]) & (schedule <= frame.index[-1])]) - len(frame)
        if missing:
            warnings.append(f"기간 내 거래소 세션 {missing}일 누락")
        if symbol.security_type != "INDEX" and not symbol.ticker.startswith("^") and frame["volume"].iloc[-1] == 0:
            warnings.append("최신 거래량 0. 거래정지 또는 거래량 데이터 확인 필요")
        frame.attrs["source"] = record.source
        return DataResult(symbol, frame, record.source, record.fetched_at, tuple(warnings))

    @staticmethod
    def _error(symbol, message, source="", fetched_at="") -> DataResult:
        return DataResult(symbol, pd.DataFrame(columns=OHLCV), source, fetched_at, error=message)

    def _naver(self, symbol: Symbol, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        # FinanceDataReader's NAVER endpoint, with an explicit HTTP timeout.
        response = requests.get(
            "https://fchart.stock.naver.com/sise.nhn",
            params={"timeframe": "day", "count": 6000, "requestType": 0, "symbol": symbol.ticker},
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        items = ElementTree.fromstring(response.content).findall(".//item")
        rows = [item.attrib["data"].split("|") for item in items if item.attrib.get("data")]
        if not rows:
            raise ValueError("NAVER에서 해당 일봉을 반환하지 않았습니다.")
        frame = pd.DataFrame(rows, columns=["date", *OHLCV])
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("date"), format="%Y%m%d"))
        return frame.sort_index().loc[start:end]

    def _stooq(self, symbol: Symbol, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        response = requests.get(
            "https://stooq.com/q/d/l/",
            params={"s": f"{symbol.ticker.replace('.', '-').lower()}.us", "i": "d", "d1": start.strftime("%Y%m%d"), "d2": end.strftime("%Y%m%d")},
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        return pd.read_csv(io.StringIO(response.text))

    def cross_check(self, result: DataResult) -> tuple[str, ...]:
        if result.frame.empty:
            return ("교차 검증에 필요한 일봉이 없습니다.",)
        symbol = result.symbol
        if symbol.country == "KR" and result.source == _NAVER:
            return ("독립 공급원 Yahoo Finance를 사용할 수 없어 교차 검증 불가",)
        latest = result.frame.index[-1]
        start = latest - pd.Timedelta(days=385)
        name = "NAVER" if symbol.country == "KR" else "Stooq"
        try:
            raw = self._naver(symbol, start, latest) if symbol.country == "KR" else self._stooq(symbol, start, latest)
            independent, _ = normalize_ohlcv(raw)
        except Exception as exc:
            logger.info("%s %s 교차 검증 불가. %s", symbol.key, name, exc)
            return (f"{name} 독립 공급원 교차 검증 불가",)
        primary = result.frame.tail(252)
        overlap = primary.index.intersection(independent.index)
        warnings = []
        if latest not in independent.index:
            return (f"{name} 최신 거래일 {latest.date()} 없음. 교차 검증 불가",)
        pairs = [
            ("최신 종가", primary.at[latest, "close"], independent.at[latest, "close"], "close", 0.02),
            ("최신 거래량", primary.at[latest, "volume"], independent.at[latest, "volume"], "volume", 0.20),
        ]
        if len(primary) == 252 and len(overlap) == 252:
            for label, column, function in [("52주 최고가", "high", max), ("52주 최저가", "low", min)]:
                pairs.append((label, function(primary[column]), function(independent.loc[overlap, column]), "52w", 0.03))
        else:
            warnings.append(f"{name}과 52주 거래일 집합이 달라 고저가 교차 검증 불가")
        for label, reported, independent_value, metric, default in pairs:
            tolerance = float(self.config.get(f"cross_check_{metric}_tolerance", default))
            if reported == independent_value:
                continue
            if reported <= 0 or abs(independent_value / reported - 1) > tolerance:
                warnings.append(f"{name} 대비 {label} 편차 ({reported:,.2f} / {independent_value:,.2f})")
        return tuple(warnings)

"""Write screening results suitable for Korean Excel and local chart review."""

import json
import logging
import re
from pathlib import Path

import pandas as pd

from .chart_generator import make_chart, write_chart


logger = logging.getLogger(__name__)
_COLUMNS = (
    "symbol", "ticker", "name", "country", "exchange", "mode", "session", "source", "fetched_at",
    "data_status", "status", "score", "grade", "rs", "rs_session", "trend_passed", "vcp_found",
    "contractions", "vcp_forming", "pivot", "pivot_distance", "price", "dryup_ratio", "breakout_ratio",
    "stop", "planned_entry", "buy_ceiling", "breakout_date", "confirmed_date", "actionable", "new_signal",
    "market_regime", "status_reason",
)
_DETAILS = (
    "data_warnings", "trend_checks", "trend_reasons", "trend_metrics", "vcp_rationale", "vcp_alternatives",
    "segments", "score_components", "score_reasons", "risk", "volume",
)


def _safe(value):
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def result_table(rows, details=False):
    records = []
    for row in rows:
        record = {key: _safe(row.get(key)) for key in _COLUMNS}
        if details:
            record.update({key: json.dumps(row.get(key), ensure_ascii=False, default=str) for key in _DETAILS})
        records.append(record)
    return pd.DataFrame(records, columns=[*_COLUMNS, *(_DETAILS if details else ())])


def _json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def export_scan(result, output, config):
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    charts = directory / "charts"
    charts.mkdir(exist_ok=True)
    rows = result["rows"]
    result_table(rows, details=True).to_csv(directory / "all_candidates.csv", index=False, encoding="utf-8-sig")
    ready = [row for row in rows if row["status"] == "READY" and not row["stale"]]
    confirmed = [row for row in rows if row["status"] == "CONFIRMED" and row["confirmed_date"] == row["session"]
                 and not row["stale"]]
    result_table(ready, details=True).to_csv(directory / "ready_to_breakout.csv", index=False, encoding="utf-8-sig")
    result_table(confirmed, details=True).to_csv(directory / "confirmed_breakout.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(directory / "vcp_watchlist.xlsx", engine="openpyxl") as writer:
        selected = [row for row in rows if row["pivot"] is not None and row["score"] >= config["score"]["min_watchlist"]
                    and row["status"] not in {"INVALIDATED", "FAILED", "EXTENDED"} and not row["stale"]]
        result_table(selected, details=True).to_excel(writer, sheet_name="관심 후보", index=False, freeze_panes=(1, 2))
        result_table(ready).to_excel(writer, sheet_name="돌파 준비", index=False, freeze_panes=(1, 2))
        result_table(confirmed).to_excel(writer, sheet_name="금일 돌파", index=False, freeze_panes=(1, 2))
        for sheet in writer.sheets.values():
            sheet.auto_filter.ref = sheet.dimensions
    failures = pd.DataFrame(result["problems"], columns=["symbol", "country", "stage", "error", "source", "fetched_at"])
    for column in failures:
        failures[column] = failures[column].map(_safe)
    failures.to_csv(directory / "failed_tickers.csv", index=False, encoding="utf-8-sig")
    _json(directory / "scan_details.json", {
        "rows": rows, "markets": result["markets"], "config": result.get("config", config),
    })
    chart_warnings = []
    chart_rows = [row for row in rows if row["pivot"] is not None]
    for row in chart_rows[:config["output"]["chart_limit"]]:
        identifier = re.sub(r"[^a-zA-Z0-9._-]", "_", row["symbol"])
        frame = result["prices"][row["symbol"]].frame
        for period in ("daily", "weekly"):
            try:
                write_chart(make_chart(row, frame, config, period), charts / f"{identifier}_{period}",
                            png=config["output"]["chart_png"])
            except Exception as exc:
                logger.warning("차트 저장 실패: %s %s: %s", row["symbol"], period, exc)
                chart_warnings.append(f"{row['symbol']} {period}: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
    _json(directory / "scan_summary.json", {**result["summary"], "chart_warnings": chart_warnings})
    return directory


def report_directory(root, day, scope, historical=False):
    directory = Path(root) / day
    if historical:
        return directory / "replay"
    if scope == "sample":
        return directory / "sample"
    return directory

"""Record per-setup scan history and keep breakout signals idempotent."""

import json
from datetime import date, timedelta


def read_watchlist(db, mode, include_inactive=False):
    query = "SELECT * FROM watchlist WHERE mode=?"
    if not include_inactive:
        query += " AND status NOT IN ('INVALIDATED','FAILED')"
    with db.connect() as conn:
        return [dict(row) for row in conn.execute(query + " ORDER BY latest_score DESC", (mode,))]


def read_history(db, mode, symbol):
    with db.connect() as conn:
        records = conn.execute(
            "SELECT * FROM watch_history WHERE mode=? AND symbol=? ORDER BY session DESC, rowid DESC",
            (mode, symbol),
        )
        return [dict(row) for row in records]


def read_signals(db, mode):
    with db.connect() as conn:
        return {
            (row["symbol"], row["setup_id"]): dict(row)
            for row in conn.execute("SELECT * FROM signals WHERE mode=?", (mode,))
        }


def record_scan(db, mode, rows, config):
    threshold = config["score"]["min_watchlist"]
    max_wait = timedelta(weeks=config["watchlist"]["review_weeks"])
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        for row in rows:
            key = (mode, row["symbol"])
            previous = conn.execute(
                "SELECT * FROM watchlist WHERE mode=? AND symbol=?", key
            ).fetchone()
            if row.get("stale") or previous and row["session"] < previous["latest_date"]:
                continue
            status, session, pivot = (row[field] for field in ("status", "session", "pivot"))
            score, count, dryup = (row[field] for field in ("score", "contractions", "dryup_ratio"))
            if not previous and (pivot is None or score < threshold or status in {"INVALIDATED", "FAILED", "EXTENDED"}):
                if not row.get("actionable"):
                    continue
            setup_id = row["setup_id"] or (previous["setup_id"] if previous else "")
            setup_first = session
            breakout = None
            if previous and previous["setup_id"] == setup_id:
                setup_first = previous["setup_first_date"]
                breakout = previous["breakout_date"]
            if row.get("breakout_date"):
                breakout = breakout or row["breakout_date"]
            review = bool(
                not breakout and status in {"FORMING", "WATCH", "READY"}
                and date.fromisoformat(session) - date.fromisoformat(setup_first) > max_wait
            )
            reason = row.get("status_reason") if status in {"FAILED", "INVALIDATED"} else None
            if review:
                reason = f"{config['watchlist']['review_weeks']}주 초과 돌파 대기"
            first = tuple(previous[key] for key in ("first_date", "first_score", "first_pivot")) if previous else (
                session, score, pivot,
            )
            conn.execute(
                """INSERT INTO watchlist VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(mode,symbol) DO UPDATE SET
                     name=excluded.name, latest_date=excluded.latest_date,
                     latest_score=excluded.latest_score, latest_pivot=excluded.latest_pivot,
                     setup_id=excluded.setup_id, setup_first_date=excluded.setup_first_date,
                     status=excluded.status, contractions=excluded.contractions, dryup=excluded.dryup,
                     breakout_date=excluded.breakout_date, removal_reason=excluded.removal_reason,
                     review=excluded.review""",
                (*key, row["ticker"], row["name"], row["country"], row["exchange"],
                 *first, session, score, pivot, setup_id, setup_first, status,
                 count, dryup, breakout, reason, review),
            )
            conn.execute(
                """INSERT INTO watch_history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(mode,symbol,session,setup_id,status) DO UPDATE SET
                   score=excluded.score, pivot=excluded.pivot, contractions=excluded.contractions,
                   dryup=excluded.dryup, reason=excluded.reason""",
                (*key, session, setup_id, status, score, pivot, count, dryup, reason),
            )
            if breakout and row["setup_id"] and pivot is not None and row.get("pivot_confirmed_at"):
                if not (breakout > row["pivot_confirmed_at"]):
                    continue
                existing = conn.execute(
                    "SELECT 1 FROM signals WHERE symbol=? AND setup_id=? AND buy_date IS NOT NULL",
                    (row["symbol"], setup_id),
                ).fetchone()
                buy_date = session if existing is None and row.get("actionable") and status == "CONFIRMED" else None
                confirmed = row.get("confirmed_date") or (row["breakout_date"] if status == "CONFIRMED" else None)
                conn.execute(
                    """INSERT INTO signals
                       (mode,symbol,setup_id,country,first_date,confirmed_date,pivot,support,buy_date)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(mode,symbol,setup_id) DO UPDATE SET
                         confirmed_date=coalesce(signals.confirmed_date,excluded.confirmed_date),
                         buy_date=coalesce(signals.buy_date,excluded.buy_date)""",
                    (*key, setup_id, row["country"], breakout, confirmed, pivot, row.get("support"), buy_date),
                )
                row["new_signal"] = buy_date is not None


def save_snapshot(db, kind, country, session, payload):
    with db.connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?, ?)",
            (kind, country, session, json.dumps(payload, ensure_ascii=False, allow_nan=False)),
        )


def get_snapshot(db, kind, country, session):
    if db is None:
        return None, None
    with db.connect() as conn:
        record = conn.execute(
            """SELECT session,payload FROM snapshots WHERE kind=? AND country=? AND session<=?
               ORDER BY session DESC LIMIT 1""", (kind, country, session),
        ).fetchone()
    return (record["session"], json.loads(record["payload"])) if record else (None, None)


def breakout_outcomes(db, mode, country, frames, session, config):
    settings = config["market"]
    cutoff = (date.fromisoformat(session) - timedelta(days=settings["outcome_lookback_days"])).isoformat()
    with db.connect() as conn:
        signals = conn.execute(
            """SELECT * FROM signals WHERE mode=? AND country=? AND confirmed_date BETWEEN ? AND ?""",
            (mode, country, cutoff, session),
        ).fetchall()
        for signal in signals:
            if signal["outcome"] or signal["symbol"] not in frames:
                continue
            frame = frames[signal["symbol"]]
            confirmed = signal["confirmed_date"]
            breakout = signal["first_date"]
            if breakout not in frame.index:
                continue
            bars = frame.loc[confirmed:].iloc[1:1 + settings["outcome_sessions"]]
            basis = frame.loc[breakout]
            factor = float(basis["close"] / basis.get("raw_close", basis["close"]))
            pivot = signal["pivot"] * factor
            support = (signal["support"] or signal["pivot"]) * factor
            outcome = None
            for bar in bars.itertuples():
                if bar.close < support:
                    outcome = "FAILED"
                    break
                if bar.high >= pivot * (1 + settings["outcome_gain"]):
                    outcome = "SUCCESS"
                    break
            if outcome is None and len(bars) == settings["outcome_sessions"]:
                outcome = "FAILED"
            if outcome:
                conn.execute(
                    "UPDATE signals SET outcome=? WHERE mode=? AND symbol=? AND setup_id=?",
                    (outcome, mode, signal["symbol"], signal["setup_id"]),
                )
        counts = conn.execute(
            """SELECT coalesce(outcome,'PENDING') AS status, count(*) AS n
               FROM signals WHERE mode=? AND country=? AND confirmed_date BETWEEN ? AND ? GROUP BY status""",
            (mode, country, cutoff, session),
        )
        return {row["status"]: row["n"] for row in counts}

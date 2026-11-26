"""SQLite transactions and schema for scanner and user history."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path


class Database:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS watchlist (
                    mode TEXT NOT NULL, symbol TEXT NOT NULL, ticker TEXT NOT NULL,
                    name TEXT NOT NULL, country TEXT NOT NULL, exchange TEXT NOT NULL,
                    first_date TEXT NOT NULL, first_score REAL NOT NULL, first_pivot REAL NOT NULL,
                    latest_date TEXT NOT NULL, latest_score REAL NOT NULL, latest_pivot REAL,
                    setup_id TEXT NOT NULL, setup_first_date TEXT NOT NULL, status TEXT NOT NULL,
                    contractions INTEGER NOT NULL, dryup REAL, breakout_date TEXT,
                    removal_reason TEXT, review INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (mode, symbol)
                );
                CREATE TABLE IF NOT EXISTS watch_history (
                    mode TEXT NOT NULL, symbol TEXT NOT NULL, session TEXT NOT NULL,
                    setup_id TEXT NOT NULL, status TEXT NOT NULL, score REAL NOT NULL,
                    pivot REAL, contractions INTEGER NOT NULL, dryup REAL, reason TEXT,
                    PRIMARY KEY (mode, symbol, session, setup_id, status)
                );
                CREATE TABLE IF NOT EXISTS signals (
                    mode TEXT NOT NULL, symbol TEXT NOT NULL, setup_id TEXT NOT NULL,
                    country TEXT NOT NULL, first_date TEXT NOT NULL, confirmed_date TEXT,
                    pivot REAL NOT NULL, support REAL, outcome TEXT, buy_date TEXT,
                    PRIMARY KEY (mode, symbol, setup_id)
                );
                CREATE TABLE IF NOT EXISTS snapshots (
                    kind TEXT NOT NULL, country TEXT NOT NULL, session TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (kind, country, session)
                );
                CREATE TABLE IF NOT EXISTS schedule (
                    mode TEXT NOT NULL, country TEXT NOT NULL, session TEXT NOT NULL, scope TEXT NOT NULL,
                    PRIMARY KEY (mode, country, session)
                );
                CREATE TABLE IF NOT EXISTS schedule_claims (
                    mode TEXT NOT NULL, country TEXT NOT NULL, session TEXT NOT NULL, expires_at TEXT NOT NULL,
                    PRIMARY KEY (mode, country, session)
                );
                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, ticker TEXT NOT NULL,
                    name TEXT NOT NULL, country TEXT NOT NULL, exchange TEXT NOT NULL,
                    entry_date TEXT NOT NULL, entry REAL NOT NULL CHECK (entry > 0),
                    shares INTEGER NOT NULL CHECK (shares > 0), stop REAL NOT NULL CHECK (stop > 0),
                    pivot REAL, setup_id TEXT, exit_date TEXT, exit_price REAL
                );
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

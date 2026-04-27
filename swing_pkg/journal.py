# filename: swing_pkg/journal.py
"""
Trade journal — SQLite backend.
Schema: trades table + snapshots of key metrics at entry.
All reads/writes go through JournalDB.
"""
from __future__ import annotations

import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS trades (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker        TEXT    NOT NULL,
    side          TEXT    NOT NULL CHECK(side IN ('LONG','SHORT')),
    quantity      REAL    NOT NULL,
    entry_price   REAL    NOT NULL,
    exit_price    REAL,
    entry_date    TEXT    NOT NULL,
    exit_date     TEXT,
    status        TEXT    NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','CLOSED')),
    conviction    REAL,
    label         TEXT,
    rsi_14        REAL,
    adx           REAL,
    ann_vol       REAL,
    beta          REAL,
    notes         TEXT,
    strategy      TEXT
);
"""


class JournalDB:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_DDL)
        self._conn.commit()

    # ── writes ────────────────────────────────────────────────

    def add_trade(self, ticker: str, side: str, quantity: float,
                  entry_price: float, entry_date: str | None = None,
                  conviction: float | None = None, label: str | None = None,
                  rsi_14: float | None = None, adx: float | None = None,
                  ann_vol: float | None = None, beta: float | None = None,
                  notes: str = "", strategy: str = "") -> int:
        entry_date = entry_date or datetime.now().strftime("%Y-%m-%d")
        cur = self._conn.execute(
            """INSERT INTO trades
               (ticker,side,quantity,entry_price,entry_date,
                conviction,label,rsi_14,adx,ann_vol,beta,notes,strategy)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ticker.upper(), side.upper(), quantity, entry_price, entry_date,
             conviction, label, rsi_14, adx, ann_vol, beta, notes, strategy),
        )
        self._conn.commit()
        return cur.lastrowid

    def close_trade(self, trade_id: int, exit_price: float,
                    exit_date: str | None = None) -> None:
        exit_date = exit_date or datetime.now().strftime("%Y-%m-%d")
        self._conn.execute(
            "UPDATE trades SET exit_price=?,exit_date=?,status='CLOSED' WHERE id=?",
            (exit_price, exit_date, trade_id),
        )
        self._conn.commit()

    def delete_trade(self, trade_id: int) -> None:
        self._conn.execute("DELETE FROM trades WHERE id=?", (trade_id,))
        self._conn.commit()

    # ── reads ─────────────────────────────────────────────────

    def all_trades(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM trades ORDER BY entry_date DESC", self._conn)

    def open_trades(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM trades WHERE status='OPEN' ORDER BY entry_date DESC", self._conn)

    def closed_trades(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM trades WHERE status='CLOSED' ORDER BY exit_date DESC", self._conn)

    # ── analytics ─────────────────────────────────────────────

    def analytics(self) -> dict:
        df = self.closed_trades()
        if df.empty:
            return {"n_closed": 0, "hit_rate": None, "avg_return": None,
                    "avg_return_by_bucket": {}, "max_drawdown": None}

        df["pl_pct"] = np.where(
            df["side"] == "LONG",
            (df["exit_price"] - df["entry_price"]) / df["entry_price"] * 100,
            (df["entry_price"] - df["exit_price"]) / df["entry_price"] * 100,
        )
        winners  = (df["pl_pct"] > 0).sum()
        hit_rate = winners / len(df) * 100

        # by conviction bucket
        def bucket(c):
            if pd.isna(c):     return "Unknown"
            if c >= 75:        return "Hi-Conv (75+)"
            if c >= 60:        return "Bull (60-75)"
            if c >= 45:        return "Neutral (45-60)"
            return "Bear (<45)"

        df["bucket"] = df["conviction"].apply(bucket)
        by_bucket = df.groupby("bucket")["pl_pct"].agg(["mean", "count"]).round(2).to_dict("index")

        # equity curve & max drawdown
        sorted_df  = df.sort_values("exit_date")
        cum_rets   = (1 + sorted_df["pl_pct"] / 100).cumprod()
        roll_max   = cum_rets.cummax()
        drawdown   = (cum_rets - roll_max) / roll_max * 100
        max_dd     = float(drawdown.min())

        return {
            "n_closed":           len(df),
            "n_open":             len(self.open_trades()),
            "hit_rate":           round(hit_rate, 1),
            "avg_return":         round(df["pl_pct"].mean(), 2),
            "avg_winner":         round(df.loc[df["pl_pct"] > 0, "pl_pct"].mean(), 2) if winners else 0,
            "avg_loser":          round(df.loc[df["pl_pct"] <= 0, "pl_pct"].mean(), 2) if len(df) > winners else 0,
            "max_drawdown":       round(max_dd, 2),
            "avg_return_by_bucket": by_bucket,
            "pl_series":          sorted_df["pl_pct"].tolist(),
            "cum_series":         cum_rets.tolist(),
            "tickers":            sorted_df["ticker"].tolist(),
        }

    def close(self) -> None:
        self._conn.close()

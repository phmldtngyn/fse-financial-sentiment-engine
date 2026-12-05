"""Forward out-of-sample paper-trading ledger backed by SQLite.

Records daily T+1 predictions (expected return, VaR 10%, sector weight w_t, stock weights)
strictly BEFORE the target session opens, and settles them once realized returns arrive.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class PaperSignal:
    """Single-session T+1 forecast & portfolio recommendation."""

    signal_date: str  # Date T when signal is generated (after ATC)
    target_trade_date: str  # Session T+1 being traded
    sentiment_source: str
    pred_return: float
    pred_log_volume: Optional[float] = None
    pred_sentiment_next: Optional[float] = None
    var_10: Optional[float] = None
    sector_weight: float = 0.0
    stock_weights: Optional[Dict[str, float]] = None


class PaperTradingLedger:
    """SQLite-backed forward paper-trading ledger for verifiable live OOS tracking."""

    def __init__(
        self,
        db_path: str | Path = "data/processed/paper_trading.db",
        fee_bps_per_side: float = 15.0,
        sell_tax_bps: float = 10.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.fee_bps_per_side = fee_bps_per_side
        self.sell_tax_bps = sell_tax_bps
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_signals (
                    target_trade_date TEXT NOT NULL,
                    sentiment_source TEXT NOT NULL,
                    signal_date TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    pred_return REAL NOT NULL,
                    pred_log_volume REAL,
                    pred_sentiment_next REAL,
                    var_10 REAL,
                    sector_weight REAL NOT NULL,
                    stock_weights_json TEXT,
                    realized_return REAL,
                    turnover REAL,
                    net_strategy_return REAL,
                    var_breach INTEGER,
                    direction_hit INTEGER,
                    settled_at TEXT,
                    PRIMARY KEY (target_trade_date, sentiment_source)
                )
                """
            )
            conn.commit()

    def record_daily_signal(self, signal: PaperSignal) -> None:
        """Persist a T+1 signal before the target session closes."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        weights_json = json.dumps(signal.stock_weights or {}, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_signals (
                    target_trade_date, sentiment_source, signal_date, recorded_at,
                    pred_return, pred_log_volume, pred_sentiment_next, var_10,
                    sector_weight, stock_weights_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(target_trade_date, sentiment_source) DO UPDATE SET
                    signal_date = excluded.signal_date,
                    recorded_at = excluded.recorded_at,
                    pred_return = excluded.pred_return,
                    pred_log_volume = excluded.pred_log_volume,
                    pred_sentiment_next = excluded.pred_sentiment_next,
                    var_10 = excluded.var_10,
                    sector_weight = excluded.sector_weight,
                    stock_weights_json = excluded.stock_weights_json
                WHERE settled_at IS NULL
                """,
                (
                    signal.target_trade_date,
                    signal.sentiment_source,
                    signal.signal_date,
                    now_iso,
                    float(signal.pred_return),
                    signal.pred_log_volume,
                    signal.pred_sentiment_next,
                    signal.var_10,
                    float(np.clip(signal.sector_weight, 0.0, 1.0)),
                    weights_json,
                ),
            )
            conn.commit()

    def settle_session(
        self,
        target_trade_date: str,
        realized_sector_return: float,
        sentiment_source: str = "model",
        realized_ticker_returns: Optional[Dict[str, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Settle a previously recorded signal against realized market returns."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM paper_signals
                WHERE target_trade_date = ? AND sentiment_source = ?
                """,
                (target_trade_date, sentiment_source),
            ).fetchone()
            if row is None:
                return None

            prev_row = conn.execute(
                """
                SELECT sector_weight, stock_weights_json FROM paper_signals
                WHERE sentiment_source = ? AND target_trade_date < ?
                ORDER BY target_trade_date DESC LIMIT 1
                """,
                (sentiment_source, target_trade_date),
            ).fetchone()

            w_cur = float(row["sector_weight"])
            w_prev = float(prev_row["sector_weight"]) if prev_row is not None else 0.0
            stock_w = json.loads(row["stock_weights_json"] or "{}")

            if stock_w and realized_ticker_returns:
                gross_ret = sum(
                    float(w) * float(realized_ticker_returns.get(t, realized_sector_return))
                    for t, w in stock_w.items()
                )
                prev_stock_w = json.loads(prev_row["stock_weights_json"] or "{}") if prev_row else {}
                all_t = set(stock_w) | set(prev_stock_w)
                turnover = sum(abs(float(stock_w.get(t, 0.0)) - float(prev_stock_w.get(t, 0.0))) for t in all_t)
                sell_turn = sum(max(0.0, float(prev_stock_w.get(t, 0.0)) - float(stock_w.get(t, 0.0))) for t in all_t)
            else:
                gross_ret = w_cur * float(realized_sector_return)
                turnover = abs(w_cur - w_prev)
                sell_turn = max(0.0, w_prev - w_cur)

            cost = (turnover * self.fee_bps_per_side + sell_turn * self.sell_tax_bps) / 10_000.0
            net_ret = gross_ret - cost

            var_10 = row["var_10"]
            var_breach = int(realized_sector_return < float(var_10)) if var_10 is not None else None
            pred_ret = float(row["pred_return"])
            direction_hit = int((pred_ret >= 0 and realized_sector_return >= 0) or (pred_ret < 0 and realized_sector_return < 0))
            settled_at = dt.datetime.now(dt.timezone.utc).isoformat()

            conn.execute(
                """
                UPDATE paper_signals
                SET realized_return = ?, turnover = ?, net_strategy_return = ?,
                    var_breach = ?, direction_hit = ?, settled_at = ?
                WHERE target_trade_date = ? AND sentiment_source = ?
                """,
                (
                    float(realized_sector_return),
                    float(turnover),
                    float(net_ret),
                    var_breach,
                    direction_hit,
                    settled_at,
                    target_trade_date,
                    sentiment_source,
                ),
            )
            conn.commit()
            return {
                "target_trade_date": target_trade_date,
                "sentiment_source": sentiment_source,
                "realized_return": float(realized_sector_return),
                "net_strategy_return": float(net_ret),
                "turnover": float(turnover),
                "var_breach": var_breach,
                "direction_hit": direction_hit,
            }

    def get_history_df(self, sentiment_source: Optional[str] = None) -> pd.DataFrame:
        """Return full paper-trading ledger as a DataFrame."""
        query = "SELECT * FROM paper_signals"
        params: tuple[Any, ...] = ()
        if sentiment_source:
            query += " WHERE sentiment_source = ?"
            params = (sentiment_source,)
        query += " ORDER BY target_trade_date ASC"
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def get_summary(self, sentiment_source: Optional[str] = None) -> Dict[str, Any]:
        """Compute aggregate forward out-of-sample KPIs."""
        df = self.get_history_df(sentiment_source=sentiment_source)
        if df.empty:
            return {
                "total_signals": 0,
                "settled_sessions": 0,
                "cumulative_net_return": 0.0,
                "net_sharpe": 0.0,
                "hit_rate": 0.0,
                "var_10_breach_rate": 0.0,
                "avg_turnover": 0.0,
            }

        settled = df[df["settled_at"].notna()].copy()
        n_settled = len(settled)
        if n_settled == 0:
            return {
                "total_signals": len(df),
                "settled_sessions": 0,
                "cumulative_net_return": 0.0,
                "net_sharpe": 0.0,
                "hit_rate": 0.0,
                "var_10_breach_rate": 0.0,
                "avg_turnover": 0.0,
            }

        rets = settled["net_strategy_return"].astype(float)
        cum_ret = float((1.0 + rets).prod() - 1.0)
        std = float(rets.std(ddof=1)) if n_settled > 1 else 0.0
        sharpe = float((rets.mean() * 252.0) / (std * np.sqrt(252.0))) if std > 1e-12 else 0.0
        hit_rate = float(settled["direction_hit"].dropna().mean()) if settled["direction_hit"].notna().any() else 0.0
        breach_rate = float(settled["var_breach"].dropna().mean()) if settled["var_breach"].notna().any() else 0.0

        return {
            "total_signals": int(len(df)),
            "settled_sessions": int(n_settled),
            "cumulative_net_return": round(cum_ret, 6),
            "net_sharpe": round(sharpe, 4),
            "hit_rate": round(hit_rate, 4),
            "var_10_breach_rate": round(breach_rate, 4),
            "avg_turnover": round(float(settled["turnover"].fillna(0.0).mean()), 4),
        }

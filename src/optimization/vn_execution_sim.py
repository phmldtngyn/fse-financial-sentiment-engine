"""Vietnam stock market realistic execution simulator (T+2.5, price bands, fees, kill-switch).

Models real-world trading constraints on HOSE/HNX/UPCoM that are absent from frictionless
daily-rebalance backtests:
- T+2.5 settlement lock (newly bought shares cannot be sold until 2 trading sessions later).
- Daily ceiling/floor price-limit fill restrictions (±7% HOSE, ±10% HNX, ±15% UPCoM).
- Brokerage fee (default 15 bps/side) + Vietnam securities sell tax (10 bps) + liquidity slippage.
- Drawdown kill-switch with cooldown period.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np
import pandas as pd

EXCHANGE_PRICE_BANDS: Dict[str, float] = {
    "HOSE": 0.07,
    "HNX": 0.10,
    "UPCOM": 0.15,
}

# Default exchange mapping for the 26 Vietnamese bank tickers
DEFAULT_BANK_EXCHANGE: Dict[str, str] = {
    "VCB": "HOSE", "BID": "HOSE", "CTG": "HOSE", "TCB": "HOSE", "VPB": "HOSE",
    "MBB": "HOSE", "ACB": "HOSE", "STB": "HOSE", "SHB": "HOSE", "HDB": "HOSE",
    "LPB": "HOSE", "TPB": "HOSE", "VIB": "HOSE", "MSB": "HOSE", "OCB": "HOSE",
    "SSB": "HOSE", "EIB": "HOSE", "NAB": "HOSE",
    "BAB": "HNX", "NVB": "HNX",
    "BVB": "UPCOM", "SGB": "UPCOM", "VBB": "UPCOM", "KLB": "UPCOM",
    "PGB": "UPCOM", "ABB": "UPCOM", "PVCB": "UPCOM",
}


@dataclass
class ExecutionConfig:
    """Execution friction and risk-control parameters for Vietnam equities."""

    initial_capital_vnd: float = 1_000_000_000.0  # 1 tỷ VND
    buy_fee_bps: float = 15.0
    sell_fee_bps: float = 15.0
    sell_tax_bps: float = 10.0  # 0.1% PIT on securities sales in Vietnam
    settlement_days: int = 2  # T+2.5 => usable for afternoon sell on T+2, full session T+3 (conservative=2)
    max_participation_rate: float = 0.05  # Max 5% of daily traded value per ticker
    slippage_bps_base: float = 5.0
    max_drawdown_kill_switch: float = 0.12  # Trigger defensive mode at -12% drawdown
    kill_switch_cooldown_days: int = 10
    kill_switch_exposure_cap: float = 0.0


@dataclass
class ExecutionReport:
    """Summary metrics and daily equity curve from realistic VN market simulation."""

    daily_log: pd.DataFrame
    total_return: float
    cagr: float
    annualized_vol: float
    net_sharpe: float
    max_drawdown: float
    total_fees_and_tax_vnd: float
    avg_daily_turnover: float
    blocked_sell_events_t25: int
    blocked_limit_events: int
    kill_switch_triggers: int


class VNMarketExecutionSimulator:
    """Simulates multi-ticker daily execution under Vietnam settlement and limit rules."""

    def __init__(
        self,
        config: Optional[ExecutionConfig] = None,
        ticker_exchange: Optional[Dict[str, str]] = None,
    ) -> None:
        self.config = config or ExecutionConfig()
        self.ticker_exchange = ticker_exchange or DEFAULT_BANK_EXCHANGE

    def _is_limit_hit(self, ticker: str, daily_ret: float) -> tuple[bool, bool]:
        """Return (hit_ceiling, hit_floor) based on exchange price band."""
        exch = self.ticker_exchange.get(ticker, "HOSE")
        band = EXCHANGE_PRICE_BANDS.get(exch, 0.07)
        tol = 0.0025  # 25 bps buffer for tick-size rounding
        return (daily_ret >= band - tol), (daily_ret <= -(band - tol))

    def simulate(
        self,
        target_weights_df: pd.DataFrame,
        returns_df: pd.DataFrame,
        traded_value_vnd_df: Optional[pd.DataFrame] = None,
    ) -> ExecutionReport:
        """Run forward daily simulation over aligned date index.

        Args:
            target_weights_df: DataFrame indexed by trade_date with target weight per ticker.
            returns_df: DataFrame indexed by trade_date with daily simple return per ticker.
            traded_value_vnd_df: Optional daily traded value (VND) per ticker for liquidity cap.
        """
        common_dates = target_weights_df.index.intersection(returns_df.index)
        tickers = list(target_weights_df.columns.intersection(returns_df.columns))
        if len(common_dates) == 0 or not tickers:
            raise ValueError("target_weights_df and returns_df must share dates and tickers.")

        cash = float(self.config.initial_capital_vnd)
        settled_val: Dict[str, float] = {t: 0.0 for t in tickers}
        # Pending T+2.5 queues per ticker: deque of [remaining_sessions, value_vnd]
        pending_queues: Dict[str, Deque[List[float]]] = {t: deque() for t in tickers}

        peak_nav = cash
        cooldown_left = 0
        total_fees_vnd = 0.0
        blocked_t25 = 0
        blocked_limit = 0
        kill_triggers = 0
        records: List[Dict[str, float | str | int]] = []

        buy_cost_rate = (self.config.buy_fee_bps + self.config.slippage_bps_base) / 10_000.0
        sell_cost_rate = (
            self.config.sell_fee_bps + self.config.sell_tax_bps + self.config.slippage_bps_base
        ) / 10_000.0

        for date in common_dates:
            # 1. Advance T+2.5 settlement queues at start of session
            for t in tickers:
                q = pending_queues[t]
                for item in q:
                    item[0] -= 1
                while q and q[0][0] <= 0:
                    _, amount = q.popleft()
                    settled_val[t] += amount

            # 2. Mark-to-market open positions using today's return
            day_rets = returns_df.loc[date, tickers].fillna(0.0).to_dict()
            for t in tickers:
                r = float(day_rets[t])
                settled_val[t] *= 1.0 + r
                for item in pending_queues[t]:
                    item[1] *= 1.0 + r

            holdings_val = {
                t: settled_val[t] + sum(item[1] for item in pending_queues[t]) for t in tickers
            }
            nav_before_trade = cash + sum(holdings_val.values())

            # 3. Drawdown kill-switch check
            if nav_before_trade > peak_nav:
                peak_nav = nav_before_trade
            drawdown = (nav_before_trade / peak_nav - 1.0) if peak_nav > 0 else 0.0

            if drawdown <= -self.config.max_drawdown_kill_switch and cooldown_left == 0:
                cooldown_left = self.config.kill_switch_cooldown_days
                kill_triggers += 1

            raw_targets = target_weights_df.loc[date, tickers].fillna(0.0).to_dict()
            if cooldown_left > 0:
                scale = self.config.kill_switch_exposure_cap
                targets = {t: float(raw_targets[t]) * scale for t in tickers}
                cooldown_left -= 1
            else:
                targets = {t: max(0.0, float(raw_targets[t])) for t in tickers}

            # 4. Execute sells first (respecting T+2.5 settled balance & floor limit)
            day_traded_vnd = 0.0
            day_fees = 0.0
            for t in tickers:
                desired_val = targets[t] * nav_before_trade
                delta = desired_val - holdings_val[t]
                if delta < -1e-2:
                    sell_want = -delta
                    _, hit_floor = self._is_limit_hit(t, float(day_rets[t]))
                    if hit_floor:
                        blocked_limit += 1
                        continue
                    if sell_want > settled_val[t] + 1e-2:
                        blocked_t25 += 1
                    actual_sell = min(sell_want, settled_val[t])
                    if traded_value_vnd_df is not None and date in traded_value_vnd_df.index:
                        liq_cap = float(traded_value_vnd_df.loc[date, t]) * self.config.max_participation_rate
                        if np.isfinite(liq_cap) and liq_cap > 0:
                            actual_sell = min(actual_sell, liq_cap)
                    if actual_sell > 0:
                        fee = actual_sell * sell_cost_rate
                        settled_val[t] -= actual_sell
                        cash += actual_sell - fee
                        day_traded_vnd += actual_sell
                        day_fees += fee

            # 5. Execute buys next (respecting available cash, ceiling limit, liquidity cap)
            for t in tickers:
                cur_val = settled_val[t] + sum(item[1] for item in pending_queues[t])
                desired_val = targets[t] * nav_before_trade
                delta = desired_val - cur_val
                if delta > 1e-2 and cash > 1e-2:
                    hit_ceiling, _ = self._is_limit_hit(t, float(day_rets[t]))
                    if hit_ceiling:
                        blocked_limit += 1
                        continue
                    max_affordable = cash / (1.0 + buy_cost_rate)
                    actual_buy = min(delta, max_affordable)
                    if traded_value_vnd_df is not None and date in traded_value_vnd_df.index:
                        liq_cap = float(traded_value_vnd_df.loc[date, t]) * self.config.max_participation_rate
                        if np.isfinite(liq_cap) and liq_cap > 0:
                            actual_buy = min(actual_buy, liq_cap)
                    if actual_buy > 0:
                        fee = actual_buy * buy_cost_rate
                        cash -= actual_buy + fee
                        if self.config.settlement_days > 0:
                            pending_queues[t].append([float(self.config.settlement_days), actual_buy])
                        else:
                            settled_val[t] += actual_buy
                        day_traded_vnd += actual_buy
                        day_fees += fee

            total_fees_vnd += day_fees
            nav_after = cash + sum(
                settled_val[t] + sum(item[1] for item in pending_queues[t]) for t in tickers
            )
            turnover = day_traded_vnd / max(nav_before_trade, 1.0)
            gross_exposure = 1.0 - (cash / max(nav_after, 1.0))

            records.append(
                {
                    "trade_date": str(pd.Timestamp(date).date()),
                    "nav_vnd": nav_after,
                    "cash_vnd": cash,
                    "gross_exposure": gross_exposure,
                    "turnover": turnover,
                    "fees_vnd": day_fees,
                    "drawdown": drawdown,
                    "kill_switch_active": int(cooldown_left > 0),
                }
            )

        log_df = pd.DataFrame(records)
        log_df["daily_return"] = log_df["nav_vnd"].pct_change().fillna(0.0)

        n_days = len(log_df)
        total_ret = float(log_df["nav_vnd"].iloc[-1] / self.config.initial_capital_vnd - 1.0)
        cagr = float((1.0 + total_ret) ** (252.0 / max(n_days, 1)) - 1.0) if total_ret > -1.0 else -1.0
        ann_vol = float(log_df["daily_return"].std(ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
        mean_ret = float(log_df["daily_return"].mean())
        sharpe = float((mean_ret * 252.0) / ann_vol) if ann_vol > 1e-12 else 0.0
        cum_max = log_df["nav_vnd"].cummax()
        max_dd = float((log_df["nav_vnd"] / cum_max - 1.0).min())

        return ExecutionReport(
            daily_log=log_df,
            total_return=total_ret,
            cagr=cagr,
            annualized_vol=ann_vol,
            net_sharpe=sharpe,
            max_drawdown=max_dd,
            total_fees_and_tax_vnd=total_fees_vnd,
            avg_daily_turnover=float(log_df["turnover"].mean()),
            blocked_sell_events_t25=blocked_t25,
            blocked_limit_events=blocked_limit,
            kill_switch_triggers=kill_triggers,
        )

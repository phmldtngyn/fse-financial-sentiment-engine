"""Automated verification suite for the FSE Financial Sentiment Engine Upgrade Pack."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.strict_cutoff_guard import align_news_dataframe_strict
from src.monitoring.data_health import run_data_health_check
from src.monitoring.paper_trader import PaperSignal, PaperTradingLedger
from src.optimization.portfolio_optimizer import (
    MeanVarianceCVaROptimizer,
    OptimizationConfig,
    SentimentBlackLittermanOptimizer,
)
from src.optimization.vn_execution_sim import ExecutionConfig, VNMarketExecutionSimulator
from src.rag.explainer import SentimentExplainer


class TestFSEUpgradePack(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.tickers = ["VCB", "BID", "CTG", "TCB", "MBB", "SGB"]
        dates = pd.bdate_range("2026-01-02", periods=90)
        self.returns_df = pd.DataFrame(
            rng.normal(0.0005, 0.015, size=(len(dates), len(self.tickers))),
            index=dates,
            columns=self.tickers,
        )
        self.adv_vnd = {
            "VCB": 120e9,
            "BID": 80e9,
            "CTG": 95e9,
            "TCB": 150e9,
            "MBB": 110e9,
            "SGB": 1.2e9,  # Illiquid -> should be filtered out under 5B VND threshold
        }
        self.sent = {"VCB": 0.65, "TCB": 0.40, "BID": -0.35, "MBB": 0.15}

    def test_black_litterman_and_mv_cvar_optimizers(self) -> None:
        cfg = OptimizationConfig(min_adv_vnd=5e9, max_weight_per_ticker=0.35)
        bl = SentimentBlackLittermanOptimizer(cfg).allocate(
            returns_window=self.returns_df,
            ticker_sentiment=self.sent,
            sector_exposure=0.80,
            adv_vnd=self.adv_vnd,
        )
        self.assertAlmostEqual(bl.sector_gross_exposure, 0.80, places=3)
        self.assertAlmostEqual(bl.cash_weight, 0.20, places=3)
        self.assertIn("SGB", bl.filtered_out_tickers)
        self.assertEqual(bl.weights["SGB"], 0.0)
        self.assertGreater(bl.weights["VCB"], bl.weights["BID"])

        mv = MeanVarianceCVaROptimizer(cfg).allocate(
            returns_window=self.returns_df,
            ticker_sentiment=self.sent,
            sector_exposure=0.60,
            adv_vnd=self.adv_vnd,
        )
        self.assertAlmostEqual(mv.sector_gross_exposure, 0.60, places=3)
        self.assertEqual(mv.weights["SGB"], 0.0)

    def test_vn_execution_t25_and_price_limits(self) -> None:
        # Force a buy on day 0 and an immediate sell on day 1 -> T+2.5 must block sell on day 1
        dates = self.returns_df.index[:15]
        rets = self.returns_df.loc[dates, ["VCB", "TCB"]].copy()
        rets.iloc[0] = 0.005
        rets.iloc[1] = -0.01
        rets.iloc[5, 0] = 0.069  # Ceiling hit on HOSE -> should block buy

        targets = pd.DataFrame(0.0, index=dates, columns=["VCB", "TCB"])
        targets.iloc[0] = [0.5, 0.5]
        targets.iloc[1] = [0.0, 0.0]  # Attempt immediate T+1 sell
        targets.iloc[5] = [0.6, 0.2]  # Attempt buy at ceiling

        rep = VNMarketExecutionSimulator(ExecutionConfig(settlement_days=2)).simulate(targets, rets)
        self.assertGreaterEqual(rep.blocked_sell_events_t25, 1)
        self.assertGreaterEqual(rep.blocked_limit_events, 1)
        self.assertEqual(len(rep.daily_log), len(dates))

    def test_strict_cutoff_1445_atc_alignment(self) -> None:
        df = pd.DataFrame(
            {
                "published_at": [
                    "2026-03-02 10:15:00",  # Monday before 14:45 -> 2026-03-02
                    "2026-03-02 14:50:00",  # Monday after 14:45 ATC -> 2026-03-03
                    "2026-03-07 09:00:00",  # Saturday -> Monday 2026-03-09
                    "2026-03-03",           # Date-only -> conservatively shifted to 2026-03-04
                ],
                "text": ["a", "b", "c", "d"],
            }
        )
        aligned, audit = align_news_dataframe_strict(df, ts_col="published_at")
        self.assertEqual(
            aligned["trade_date"].tolist(),
            ["2026-03-02", "2026-03-03", "2026-03-09", "2026-03-04"],
        )
        self.assertTrue(audit.passed)
        self.assertEqual(audit.missing_time_component_rows, 1)

    def test_data_health_and_paper_trading_and_explainer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            merged_csv = tdir / "merged.csv"
            dates = pd.bdate_range("2026-01-02", periods=40)
            pd.DataFrame(
                {
                    "trade_date": [d.date().isoformat() for d in dates],
                    "avg_return": np.linspace(-0.01, 0.01, len(dates)),
                    "avg_range": np.full(len(dates), 0.02),
                    "S_t_model": np.linspace(-0.2, 0.2, len(dates)),
                }
            ).to_csv(merged_csv, index=False)

            health = run_data_health_check(
                merged_path=merged_csv,
                news_probs_path=None,
                output_json=tdir / "health.json",
                as_of_date=dates[-1].date(),
            )
            self.assertEqual(health.status, "OK")
            self.assertTrue((tdir / "health.json").exists())

            ledger = PaperTradingLedger(db_path=tdir / "paper.db")
            ledger.record_daily_signal(
                PaperSignal(
                    signal_date="2026-03-02",
                    target_trade_date="2026-03-03",
                    sentiment_source="model",
                    pred_return=0.008,
                    var_10=-0.02,
                    sector_weight=0.75,
                )
            )
            settled = ledger.settle_session("2026-03-03", realized_sector_return=0.012, sentiment_source="model")
            self.assertIsNotNone(settled)
            self.assertEqual(settled["direction_hit"], 1)
            self.assertEqual(settled["var_breach"], 0)
            summary = ledger.get_summary("model")
            self.assertEqual(summary["settled_sessions"], 1)

            news_df = pd.DataFrame(
                {
                    "trade_date": ["2026-03-02", "2026-03-03", "2026-03-03", "2026-03-03"],
                    "text": [
                        "VCB công bố lợi nhuận quý tăng trưởng ổn định",
                        "TCB và MBB ghi nhận tín dụng tăng mạnh đầu năm",
                        "BID hưởng lợi từ nới room tín dụng",
                        "SGB đối mặt áp lực nợ xấu tăng nhẹ",
                    ],
                    "prob_pos": [0.70, 0.90, 0.80, 0.10],
                    "prob_neg": [0.10, 0.05, 0.10, 0.80],
                }
            )
            exp = SentimentExplainer().explain_date(target_date="2026-03-03", top_k=2, news_df=news_df)
            self.assertEqual(exp.n_articles, 3)
            self.assertIn("TCB", exp.ticker_breakdown)
            self.assertIn("SGB", exp.ticker_breakdown)


if __name__ == "__main__":
    unittest.main()

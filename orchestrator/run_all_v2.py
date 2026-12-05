"""End-to-end Orchestrator v2 for FSE Financial Sentiment Engine.

Extends ``orchestrator/run_all.py`` by closing the gap between daily ingestion and the
core ANN v4 forecasting + portfolio pipeline:
  1. Runs the original ``orchestrator/run_all.py`` steps (crawl, PhoBERT inference,
     Vietstock prices, S_t merge, K4 correlation, response curves, relevance audit).
  2. Enforces strict HOSE 14:45 ATC news-session alignment & look-ahead audit.
  3. Runs automated data-health checks (freshness, missingness, sentiment drift).
  4. Executes ``scripts/10_ann_sentiment_dynamics.py`` (and optionally ``03``-``09``).
  5. Records today's live T+1 forecast & settles yesterday's session in PaperTradingLedger.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.strict_cutoff_guard import align_news_dataframe_strict
from src.monitoring.data_health import run_data_health_check
from src.monitoring.paper_trader import PaperSignal, PaperTradingLedger


def _run_py(script_rel: str, extra_args: Optional[List[str]] = None, timeout: int = 3600) -> bool:
    cmd = [sys.executable, str(ROOT / script_rel)] + (extra_args or [])
    print(f"[run_all_v2] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), timeout=timeout, check=False)
    if proc.returncode != 0:
        print(f"[run_all_v2] FAILED ({proc.returncode}): {script_rel}")
        return False
    return True


def step_strict_cutoff_audit() -> bool:
    """Audit and enforce 14:45 ATC cutoff on news_with_probs.parquet if present."""
    news_path = ROOT / "data/processed/news_with_probs.parquet"
    if not news_path.exists():
        print(f"[run_all_v2] Skip strict cutoff audit (missing {news_path}).")
        return True
    df = pd.read_parquet(news_path)
    ts_col = next((c for c in ("published_at", "date", "trade_date") if c in df.columns), None)
    if ts_col is None:
        print("[run_all_v2] Skip strict cutoff audit (no timestamp column).")
        return True
    aligned, report = align_news_dataframe_strict(
        df,
        ts_col=ts_col,
        out_col="trade_date",
        cutoff_hour=14,
        cutoff_minute=45,
        holidays_path=ROOT / "config/holidays_vn.yaml",
    )
    out_path = ROOT / "data/processed/news_with_probs_strict_atc.parquet"
    aligned.to_parquet(out_path, index=False)
    print(
        f"[run_all_v2] Strict ATC audit: passed={report.passed}, "
        f"after_atc_shifted={report.after_atc_shifted_rows}, "
        f"missing_time={report.missing_time_component_rows}"
    )
    return report.passed


def step_data_health(abort_on_critical: bool = True) -> bool:
    """Run daily data health check and write data/processed/monitoring/health_status.json."""
    report = run_data_health_check(
        merged_path=ROOT / "data/processed/banking_with_sentiment_vietstock.parquet",
        news_probs_path=ROOT / "data/processed/news_with_probs.parquet",
        output_json=ROOT / "data/processed/monitoring/health_status.json",
    )
    print(
        f"[run_all_v2] Data health: {report.status} | latest={report.latest_trade_date} "
        f"| warnings={len(report.warnings)} | errors={len(report.errors)}"
    )
    if abort_on_critical and report.status == "CRITICAL":
        return False
    return True


def step_ann_and_econometrics(
    sentiment_source: str = "both",
    with_econometrics: bool = False,
) -> bool:
    """Run core ANN v4 forecast script (and optional 03-09 econometric suite)."""
    ok = True
    if with_econometrics:
        for script in (
            "scripts/03_robustness_battery.py",
            "scripts/04_granger_causality.py",
            "scripts/05_var_irf.py",
            "scripts/06_egarch_x.py",
            "scripts/07_partial_correlation.py",
            "scripts/08_event_study.py",
            "scripts/09_forecast_comparison.py",
        ):
            if (ROOT / script).exists():
                ok = _run_py(script) and ok

    ok = _run_py(
        "scripts/10_ann_sentiment_dynamics.py",
        extra_args=["--sentiment-source", sentiment_source],
    ) and ok
    return ok


def step_paper_trading_sync(sentiment_source: str = "model") -> bool:
    """Settle latest realized session and log new live_forecast into PaperTradingLedger."""
    ledger = PaperTradingLedger(db_path=ROOT / "data/processed/paper_trading.db")
    merged_path = ROOT / "data/processed/banking_with_sentiment_vietstock.parquet"

    # 1. Settle any open sessions using realized avg_return from merged dataset
    if merged_path.exists():
        df = pd.read_parquet(merged_path)
        dcol = next((c for c in ("trade_date", "date") if c in df.columns), None)
        if dcol and "avg_return" in df.columns:
            tail = df[[dcol, "avg_return"]].dropna().tail(10)
            for _, row in tail.iterrows():
                d_str = str(pd.Timestamp(row[dcol]).date())
                ledger.settle_session(
                    target_trade_date=d_str,
                    realized_sector_return=float(row["avg_return"]),
                    sentiment_source=sentiment_source,
                )

    # 2. Record new live_forecast from ann_academic_report.json
    candidates = [
        ROOT / "data/processed/ann_dynamics" / sentiment_source / "ann_academic_report.json",
        ROOT / "data/processed/ann_dynamics/ann_academic_report.json",
    ]
    report_path = next((p for p in candidates if p.exists()), None)
    if report_path is None:
        print("[run_all_v2] Skip paper-trading record (ann_academic_report.json not found).")
        return True

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    live = payload.get("live_forecast") or {}
    if not live:
        print("[run_all_v2] No live_forecast block in ann_academic_report.json.")
        return True

    sig_date = str(live.get("as_of_date") or live.get("signal_date") or pd.Timestamp.today().date())
    tgt_date = str(
        live.get("target_date")
        or (pd.Timestamp(sig_date) + pd.tseries.offsets.BDay(1)).date()
    )
    signal = PaperSignal(
        signal_date=sig_date,
        target_trade_date=tgt_date,
        sentiment_source=sentiment_source,
        pred_return=float(live.get("pred_avg_return", live.get("avg_return", 0.0))),
        pred_log_volume=live.get("pred_log_volume"),
        pred_sentiment_next=live.get("pred_S_t"),
        var_10=live.get("var_10", live.get("q10")),
        sector_weight=float(live.get("portfolio_weight", live.get("w_t", 0.0))),
    )
    ledger.record_daily_signal(signal)
    summary = ledger.get_summary(sentiment_source=sentiment_source)
    print(f"[run_all_v2] Paper-trading synced: {summary}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="FSE Engine End-to-End Orchestrator v2")
    parser.add_argument("--skip-legacy-run-all", action="store_true", help="Skip orchestrator/run_all.py")
    parser.add_argument("--sentiment-source", default="both", choices=["model", "gemini", "both"])
    parser.add_argument("--with-econometrics", action="store_true", help="Also run scripts/03..09")
    parser.add_argument("--allow-critical-health", action="store_true")
    args = parser.parse_args()

    if not args.skip_legacy_run_all and (ROOT / "orchestrator/run_all.py").exists():
        if not _run_py("orchestrator/run_all.py"):
            return 1

    step_strict_cutoff_audit()
    if not step_data_health(abort_on_critical=not args.allow_critical_health):
        print("[run_all_v2] Aborting due to CRITICAL data health check.")
        return 2

    if not step_ann_and_econometrics(
        sentiment_source=args.sentiment_source,
        with_econometrics=args.with_econometrics,
    ):
        return 3

    sources = ["model", "gemini"] if args.sentiment_source == "both" else [args.sentiment_source]
    for src in sources:
        step_paper_trading_sync(sentiment_source=src)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

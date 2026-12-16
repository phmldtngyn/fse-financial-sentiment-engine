"""End-to-End Orchestrator for FSE Financial Sentiment Engine.

Cleanly split into 2 daily command modes:

  1) FULL DAILY CRAWL + TRAIN (overwrites checkpoints/latest/):
       python orchestrator/run_pipeline.py --mode train

  2) FAST DAILY CRAWL + PREDICT (reuses latest trained checkpoints, no re-training):
       python orchestrator/run_pipeline.py --mode predict

Both modes share the exact same causal ingestion & data-health pipeline:
  crawl news & Vietstock prices -> PhoBERT sentiment -> strict 14:45 HOSE ATC cutoff ->
  data health check -> (train OR predict) -> PaperTradingLedger sync -> Web-App JSON payload.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.strict_cutoff_guard import align_news_dataframe_strict
from src.monitoring.data_health import run_data_health_check
from src.monitoring.paper_trader import PaperSignal, PaperTradingLedger


def _run_py(script_rel: str, extra_args: Optional[List[str]] = None, timeout: int = 7200) -> bool:
    cmd = [sys.executable, str(ROOT / script_rel)] + (extra_args or [])
    print(f"[run_pipeline] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), timeout=timeout, check=False)
    if proc.returncode != 0:
        print(f"[run_pipeline] FAILED (exit={proc.returncode}): {script_rel}")
        return False
    return True


# ---------------------------------------------------------------------------
# SHARED SEGMENT: Crawl, Price Refresh, Strict 14:45 ATC & Data Health
# ---------------------------------------------------------------------------


def step_ingest_and_prepare(
    skip_crawl: bool = False,
    allow_critical_health: bool = False,
) -> bool:
    """Shared ingestion pipeline executed by both --mode train and --mode predict."""
    if not skip_crawl and (ROOT / "orchestrator/run_all.py").exists():
        if not _run_py("orchestrator/run_all.py"):
            return False

    # Strict HOSE 14:45 ATC Cutoff Audit
    news_path = ROOT / "data/processed/news_with_probs.parquet"
    if news_path.exists():
        df = pd.read_parquet(news_path)
        ts_col = next((c for c in ("published_at", "date", "trade_date") if c in df.columns), None)
        if ts_col is not None:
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
                f"[run_pipeline] Strict ATC audit: passed={report.passed}, "
                f"after_atc_shifted={report.after_atc_shifted_rows}, "
                f"missing_time={report.missing_time_component_rows}"
            )

    # Automated Data Health Gate
    report = run_data_health_check(
        merged_path=ROOT / "data/processed/banking_with_sentiment_vietstock.parquet",
        news_probs_path=ROOT / "data/processed/news_with_probs.parquet",
        output_json=ROOT / "data/processed/monitoring/health_status.json",
    )
    print(
        f"[run_pipeline] Data health: {report.status} | latest={report.latest_trade_date} "
        f"| warnings={len(report.warnings)} | errors={len(report.errors)}"
    )
    if not allow_critical_health and report.status == "CRITICAL":
        print("[run_pipeline] Aborting due to CRITICAL data health status.")
        return False
    return True


# ---------------------------------------------------------------------------
# SEGMENT 1 (--mode train): Full Training + Atomic Overwrite of checkpoints/latest
# ---------------------------------------------------------------------------


def step_train_models(
    sentiment_source: str,
    models: str,
    seq_len: int,
    with_econometrics: bool = False,
    skip_walkforward: bool = False,
) -> bool:
    """Train all selected architectures + Regime-Gated MoE & overwrite checkpoints/latest."""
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

    sources = ["model", "gemini"] if sentiment_source == "both" else [sentiment_source]
    for src in sources:
        extra = [
            "--mode",
            "train",
            "--models",
            models,
            "--sentiment-source",
            src,
            "--seq-len",
            str(seq_len),
        ]
        if skip_walkforward:
            extra.append("--skip-walkforward")
        ok = _run_py("scripts/11_benchmark_dl_architectures.py", extra_args=extra) and ok
    return ok


# ---------------------------------------------------------------------------
# SEGMENT 2 (--mode predict): Fast Inference Using Latest Overwritten Checkpoints
# ---------------------------------------------------------------------------


def step_predict_from_latest(
    sentiment_source: str,
    models: str,
) -> bool:
    """Load latest overwritten checkpoints from checkpoints/latest/ and return report."""
    ok = True
    sources = ["model", "gemini"] if sentiment_source == "both" else [sentiment_source]
    for src in sources:
        extra = [
            "--mode",
            "predict",
            "--models",
            models,
            "--sentiment-source",
            src,
        ]
        ok = _run_py("scripts/11_benchmark_dl_architectures.py", extra_args=extra) and ok
    return ok


# ---------------------------------------------------------------------------
# POST-STEP: PaperTradingLedger Sync & Standardized Web-App Payload Export
# ---------------------------------------------------------------------------


def step_sync_paper_trading_and_webapp(sentiment_source: str = "model") -> bool:
    """Settle realized sessions, log today's T+1 forecast, and write webapp_payload.json."""
    ledger = PaperTradingLedger(db_path=ROOT / "data/processed/paper_trading.db")
    merged_path = ROOT / "data/processed/banking_with_sentiment_vietstock.parquet"

    if merged_path.exists():
        df = pd.read_parquet(merged_path)
        dcol = next((c for c in ("trade_date", "date") if c in df.columns), None)
        if dcol and "avg_return" in df.columns:
            tail = df[[dcol, "avg_return"]].dropna().tail(10)
            for _, row in tail.iterrows():
                ledger.settle_session(
                    target_trade_date=str(pd.Timestamp(row[dcol]).date()),
                    realized_sector_return=float(row["avg_return"]),
                    sentiment_source=sentiment_source,
                )

    live_candidates = [
        ROOT / "data/processed/ann_dynamics" / sentiment_source / "live_forecast_latest.json",
        ROOT / "data/processed/ann_dynamics" / sentiment_source / "ann_academic_report.json",
    ]
    report_path = next((p for p in live_candidates if p.exists()), None)
    if report_path is None:
        print(f"[run_pipeline] No live forecast JSON found for source={sentiment_source}.")
        return True

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    live = payload.get("live_forecast") or {}
    if live:
        sig_date = str(live.get("as_of_date") or pd.Timestamp.today().date())
        tgt_date = str(
            live.get("target_date")
            or (pd.Timestamp(sig_date) + pd.tseries.offsets.BDay(1)).date()
        )
        signal = PaperSignal(
            signal_date=sig_date,
            target_trade_date=tgt_date,
            sentiment_source=sentiment_source,
            pred_return=float(live.get("pred_avg_return", 0.0)),
            pred_log_volume=live.get("pred_log_volume"),
            pred_sentiment_next=live.get("pred_S_t"),
            var_10=live.get("var_10"),
            sector_weight=float(live.get("portfolio_weight", 0.0)),
        )
        ledger.record_daily_signal(signal)

    # Export standardized Web-App payload combining live forecast, benchmark, health & ledger
    health_path = ROOT / "data/processed/monitoring/health_status.json"
    bench_path = ROOT / "data/processed/ann_dynamics" / sentiment_source / "multimodel_benchmark.json"
    manifest_path = ROOT / "checkpoints/latest/manifest.json"

    webapp_payload: Dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "sentiment_source": sentiment_source,
        "live_forecast": live,
        "per_model_forecasts": payload.get("per_model_forecasts", {}),
        "benchmark": json.loads(bench_path.read_text(encoding="utf-8"))
        if bench_path.exists()
        else {},
        "checkpoints": json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {},
        "data_health": json.loads(health_path.read_text(encoding="utf-8"))
        if health_path.exists()
        else {},
        "paper_trading_summary": ledger.get_summary(sentiment_source=sentiment_source),
    }
    webapp_out = ROOT / "data/processed/webapp_payload.json"
    webapp_out.parent.mkdir(parents=True, exist_ok=True)
    webapp_out.write_text(
        json.dumps(webapp_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[run_pipeline] Updated Web-App payload: {webapp_out}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FSE Engine Orchestrator — Split into --mode train & --mode predict"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "predict"],
        required=True,
        help="train: crawl + train + overwrite checkpoints/latest | predict: crawl + infer from latest checkpoints",
    )
    parser.add_argument(
        "--models",
        default="ann,bilstm,transformer,mamba",
        help="Comma-separated models to run (ann,bilstm,transformer,mamba)",
    )
    parser.add_argument("--seq-len", type=int, default=20, help="Past trading days per sequence")
    parser.add_argument(
        "--sentiment-source",
        default="model",
        choices=["model", "gemini", "both"],
        help="Primary sentiment source (default: model = fine-tuned PhoBERT-base-v2)",
    )
    parser.add_argument("--skip-crawl", action="store_true", help="Skip orchestrator/run_all.py crawl")
    parser.add_argument("--with-econometrics", action="store_true", help="Run scripts/03..09 (train mode)")
    parser.add_argument("--skip-walkforward", action="store_true", help="Train only latest window (faster)")
    parser.add_argument("--allow-critical-health", action="store_true")
    args = parser.parse_args()

    # Step 1: Shared Crawl + 14:45 ATC Audit + Data Health
    if not step_ingest_and_prepare(
        skip_crawl=args.skip_crawl,
        allow_critical_health=args.allow_critical_health,
    ):
        return 1

    # Step 2: Mode-specific execution
    if args.mode == "train":
        if not step_train_models(
            sentiment_source=args.sentiment_source,
            models=args.models,
            seq_len=args.seq_len,
            with_econometrics=args.with_econometrics,
            skip_walkforward=args.skip_walkforward,
        ):
            return 2
    else:
        if not step_predict_from_latest(
            sentiment_source=args.sentiment_source,
            models=args.models,
        ):
            return 3

    # Step 3: Sync Paper-Trading Ledger & Standardized Web-App Payload
    sources = ["model", "gemini"] if args.sentiment_source == "both" else [args.sentiment_source]
    for src in sources:
        step_sync_paper_trading_and_webapp(sentiment_source=src)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

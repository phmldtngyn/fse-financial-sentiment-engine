"""Single-command end-to-end runner for FSE Financial Sentiment Engine.

Usage (from repo root):
    python final_run.py                  # Full analysis + ANN v4 (both) + export final_benchmark_results.txt
    python final_run.py --full           # Also runs orchestrator/run_all.py (crawl + Vietstock price refresh) first
    python final_run.py --skip-ann       # Reuse existing ANN v4 reports, only refresh econometrics & summary export
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_cmd(script_rel: str, extra_args: Optional[List[str]] = None, timeout: int = 3600) -> bool:
    script_path = ROOT / script_rel
    if not script_path.exists():
        print(f"[final_run] SKIP (not found): {script_rel}")
        return False
    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    print(f"\n[final_run] >>> {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), timeout=timeout, check=False)
    if proc.returncode != 0:
        print(f"[final_run] WARN: {script_rel} exited with code {proc.returncode} (continuing).")
        return False
    return True


def _patch_script_09_if_needed() -> None:
    p = ROOT / "scripts/09_forecast_comparison.py"
    if not p.exists():
        return
    txt = p.read_text(encoding="utf-8", errors="replace")
    if ".dayofweek()" in txt:
        p.write_text(txt.replace(".dayofweek()", ".dayofweek"), encoding="utf-8")
        print("[final_run] Patched .dayofweek() -> .dayofweek in scripts/09_forecast_comparison.py")


def _sync_merged_parquet_aliases() -> None:
    """Ensure banking_with_sentiment_vietstock.parquet has date, Sentiment_NLP, s_model, intraday_range."""
    p = ROOT / "data/processed/banking_with_sentiment_vietstock.parquet"
    if not p.exists():
        print(f"[final_run] WARN: Missing {p}")
        return

    df = pd.read_parquet(p)
    date_src = "trade_date" if "trade_date" in df.columns else ("date" if "date" in df.columns else None)
    if date_src is not None:
        df["date"] = pd.to_datetime(df[date_src], errors="coerce").dt.normalize()
    if "intraday_range" not in df.columns and "avg_range" in df.columns:
        df["intraday_range"] = df["avg_range"]

    merged_st = ROOT / "data/processed/s_t_daily_merged.csv"
    if merged_st.exists() and "date" in df.columns:
        st = pd.read_csv(merged_st)
        dcol = next((c for c in ("trade_date", "date", "ngay") if c in st.columns), None)
        if dcol is not None:
            st["date"] = pd.to_datetime(st[dcol], errors="coerce").dt.normalize()
            st = st.dropna(subset=["date"]).drop_duplicates("date")
            if "S_t_gemini" in st.columns:
                df = df.drop(columns=["Sentiment_NLP"], errors="ignore").merge(
                    st[["date", "S_t_gemini"]].rename(columns={"S_t_gemini": "Sentiment_NLP"}),
                    on="date",
                    how="left",
                )
            if "S_t_model" in st.columns:
                df = df.drop(columns=["s_model"], errors="ignore").merge(
                    st[["date", "S_t_model"]].rename(columns={"S_t_model": "s_model"}),
                    on="date",
                    how="left",
                )

    if "S_t" in df.columns:
        df["Sentiment_NLP"] = df["Sentiment_NLP"].fillna(df["S_t"]) if "Sentiment_NLP" in df.columns else df["S_t"]
        df["s_model"] = df["s_model"].fillna(df["S_t"]) if "s_model" in df.columns else df["S_t"]

    df.to_parquet(p, index=False)
    print(f"[final_run] Synced parquet columns ({len(df)} rows): {list(df.columns)}")


def _run_atc_audit_and_health() -> dict:
    """Run strict 14:45 ATC cutoff audit and daily data health check."""
    meta: dict = {"run_at": dt.datetime.now().isoformat(timespec="seconds")}

    try:
        from src.data.strict_cutoff_guard import align_news_dataframe_strict

        news_path = ROOT / "data/processed/news_with_probs.parquet"
        if news_path.exists():
            ndf = pd.read_parquet(news_path)
            ts_col = next((c for c in ("published_at", "date", "trade_date") if c in ndf.columns), None)
            if ts_col:
                aligned, audit = align_news_dataframe_strict(
                    ndf,
                    ts_col=ts_col,
                    out_col="trade_date",
                    cutoff_hour=14,
                    cutoff_minute=45,
                    holidays_path=ROOT / "config/holidays_vn.yaml",
                )
                aligned.to_parquet(ROOT / "data/processed/news_with_probs_strict_atc.parquet", index=False)
                meta["strict_atc_audit"] = audit.__dict__
                print(
                    f"[final_run] Strict ATC 14:45 audit: passed={audit.passed}, "
                    f"after_atc_shifted={audit.after_atc_shifted_rows}, "
                    f"missing_time={audit.missing_time_component_rows}"
                )
    except Exception as exc:
        meta["strict_atc_audit_error"] = str(exc)

    try:
        from src.monitoring.data_health import run_data_health_check

        health = run_data_health_check(
            merged_path=ROOT / "data/processed/banking_with_sentiment_vietstock.parquet",
            news_probs_path=ROOT / "data/processed/news_with_probs.parquet",
            output_json=ROOT / "data/processed/monitoring/health_status.json",
        )
        meta["data_health_status"] = health.status
        print(
            f"[final_run] Data health: {health.status} | latest={health.latest_trade_date} "
            f"| warnings={len(health.warnings)} | errors={len(health.errors)}"
        )
    except Exception as exc:
        meta["data_health_error"] = str(exc)

    return meta


def _sync_paper_trading(sentiment_sources: List[str]) -> dict:
    summaries: dict = {}
    try:
        from orchestrator.run_all_v2 import step_paper_trading_sync
        from src.monitoring.paper_trader import PaperTradingLedger

        ledger = PaperTradingLedger(db_path=ROOT / "data/processed/paper_trading.db")
        for src in sentiment_sources:
            step_paper_trading_sync(sentiment_source=src)
            summaries[src] = ledger.get_summary(sentiment_source=src)
    except Exception as exc:
        summaries["error"] = str(exc)
    return summaries


def _export_final_summary(meta: dict, paper_summaries: dict, out_file: Path) -> None:
    sections: List[str] = [
        "==================== RUN METADATA & AUDIT ====================",
        json.dumps({"meta": meta, "paper_trading": paper_summaries}, ensure_ascii=False, indent=2),
    ]

    result_files = [
        "data/processed/monitoring/health_status.json",
        "data/processed/causality/best_lag_summary.csv",
        "data/processed/causality/toda_yamamoto_results.csv",
        "data/processed/irf/irf_summary.json",
        "data/processed/garch_x/garch_x_summary.json",
        "data/processed/garch_x/egarch_x_results.csv",
        "data/processed/partial_corr/partial_corr_summary.json",
        "data/processed/partial_corr/incremental_r2.csv",
        "data/processed/forecast/metrics_summary.csv",
        "data/processed/forecast/dm_tests.csv",
        "data/processed/ann_dynamics/gemini/ann_academic_report.md",
        "data/processed/ann_dynamics/model/ann_academic_report.md",
    ]

    for rel in result_files:
        p = ROOT / rel
        sections.append(f"\n==================== {rel} ====================")
        if p.exists():
            sections.append(p.read_text(encoding="utf-8", errors="replace"))
        else:
            sections.append("[NOT FOUND]")

    out_file.write_text("\n".join(sections), encoding="utf-8")
    print(f"\n[final_run] ALL DONE -> {out_file} ({out_file.stat().st_size:,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="FSE Engine One-Shot Final Benchmark Runner")
    parser.add_argument("--full", action="store_true", help="Run orchestrator/run_all.py (crawl + prices) first")
    parser.add_argument("--skip-ann", action="store_true", help="Skip re-running 10_ann_sentiment_dynamics.py")
    parser.add_argument("--sentiment-source", default="both", choices=["model", "gemini", "both"])
    parser.add_argument("--output", default="final_benchmark_results.txt", help="Output summary file path")
    args = parser.parse_args()

    _patch_script_09_if_needed()

    if args.full:
        _run_cmd("orchestrator/run_all.py")

    meta = _run_atc_audit_and_health()
    _sync_merged_parquet_aliases()

    # Econometric & baseline suite (basket level)
    _run_cmd("scripts/04_granger_causality.py")
    _run_cmd("scripts/05_var_irf.py")
    _run_cmd("scripts/06_egarch_x.py", ["--basket"])
    _run_cmd("scripts/07_partial_correlation.py")
    _run_cmd("scripts/09_forecast_comparison.py")

    # Core ANN Sliding-Window v4
    if not args.skip_ann:
        _run_cmd("scripts/10_ann_sentiment_dynamics.py", ["--sentiment-source", args.sentiment_source])

    sources = ["model", "gemini"] if args.sentiment_source == "both" else [args.sentiment_source]
    paper_summaries = _sync_paper_trading(sources)

    out_path = ROOT / args.output
    _export_final_summary(meta, paper_summaries, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
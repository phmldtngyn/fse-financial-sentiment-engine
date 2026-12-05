"""Daily data health, freshness, missingness, and sentiment drift checks."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class DataHealthConfig:
    """Thresholds for daily pipeline health monitoring."""

    max_price_staleness_days: int = 4  # Allows weekends + 1 holiday
    min_daily_news_ratio_vs_20d: float = 0.30
    max_missing_rate: float = 0.05
    sentiment_zscore_warn: float = 3.0
    required_merged_cols: tuple[str, ...] = ("trade_date", "avg_return", "avg_range")


@dataclass
class DataHealthReport:
    """Structured pipeline health check output."""

    checked_at: str
    status: str  # "OK" | "WARN" | "CRITICAL"
    latest_trade_date: Optional[str]
    price_staleness_days: Optional[int]
    latest_news_count: Optional[int]
    news_ratio_vs_20d: Optional[float]
    sentiment_zscore: Optional[float]
    missing_rates: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def _find_date_col(df: pd.DataFrame) -> Optional[str]:
    for c in ("trade_date", "date", "ngay"):
        if c in df.columns:
            return c
    return None


def _find_sentiment_col(df: pd.DataFrame) -> Optional[str]:
    for c in ("S_t_model", "S_t", "Sentiment_NLP", "s_model"):
        if c in df.columns:
            return c
    return None


def run_data_health_check(
    merged_path: str | Path = "data/processed/banking_with_sentiment_vietstock.parquet",
    news_probs_path: Optional[str | Path] = "data/processed/news_with_probs.parquet",
    output_json: Optional[str | Path] = "data/processed/monitoring/health_status.json",
    as_of_date: Optional[dt.date] = None,
    config: Optional[DataHealthConfig] = None,
) -> DataHealthReport:
    """Validate freshness, schema completeness, news volume, and sentiment distribution."""
    cfg = config or DataHealthConfig()
    ref_date = as_of_date or dt.date.today()
    warnings: List[str] = []
    errors: List[str] = []
    missing_rates: Dict[str, float] = {}

    latest_trade_str: Optional[str] = None
    staleness_days: Optional[int] = None
    sent_zscore: Optional[float] = None
    latest_news_count: Optional[int] = None
    news_ratio: Optional[float] = None

    mpath = Path(merged_path)
    if not mpath.exists():
        errors.append(f"Missing merged dataset: {mpath}")
    else:
        df = pd.read_parquet(mpath) if mpath.suffix == ".parquet" else pd.read_csv(mpath)
        if df.empty:
            errors.append(f"Merged dataset is empty: {mpath}")
        else:
            date_col = _find_date_col(df)
            if date_col is None:
                errors.append("No trade_date/date column found in merged dataset.")
            else:
                dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
                if dates.empty:
                    errors.append("All dates in merged dataset failed parsing.")
                else:
                    latest_d = dates.max().date()
                    latest_trade_str = latest_d.isoformat()
                    staleness_days = (ref_date - latest_d).days
                    if staleness_days > cfg.max_price_staleness_days:
                        warnings.append(
                            f"Price data stale by {staleness_days} days (latest={latest_trade_str})."
                        )

            for req in cfg.required_merged_cols:
                if req not in df.columns and not (req == "trade_date" and date_col is not None):
                    errors.append(f"Missing required column: {req}")

            # Check missingness over the last 60 rows
            tail_df = df.tail(60)
            for col in tail_df.columns:
                rate = float(tail_df[col].isna().mean())
                if rate > 0.0:
                    missing_rates[col] = round(rate, 4)
                if rate > cfg.max_missing_rate and col in ("avg_return", "avg_range", "log_volume", "S_t", "S_t_model", "Sentiment_NLP"):
                    warnings.append(f"High missing rate in {col} (last 60 rows): {rate:.1%}")

            scol = _find_sentiment_col(df)
            if scol is not None:
                s_vals = pd.to_numeric(df[scol], errors="coerce").dropna()
                if len(s_vals) >= 25:
                    base = s_vals.iloc[-61:-1] if len(s_vals) > 61 else s_vals.iloc[:-1]
                    std = float(base.std(ddof=1))
                    if std > 1e-9:
                        sent_zscore = float((s_vals.iloc[-1] - base.mean()) / std)
                        if abs(sent_zscore) >= cfg.sentiment_zscore_warn:
                            warnings.append(
                                f"Extreme sentiment shift in {scol}: z={sent_zscore:+.2f}"
                            )

    if news_probs_path is not None and Path(news_probs_path).exists():
        npath = Path(news_probs_path)
        ndf = pd.read_parquet(npath) if npath.suffix == ".parquet" else pd.read_csv(npath)
        ndate_col = _find_date_col(ndf) or ("published_at" if "published_at" in ndf.columns else None)
        if ndate_col is not None and not ndf.empty:
            ndates = pd.to_datetime(ndf[ndate_col], errors="coerce").dropna().dt.date
            daily_counts = ndates.value_counts().sort_index()
            if len(daily_counts) > 0:
                latest_news_count = int(daily_counts.iloc[-1])
                if len(daily_counts) >= 5:
                    avg20 = float(daily_counts.iloc[-21:-1].mean()) if len(daily_counts) > 1 else float(latest_news_count)
                    if avg20 > 0:
                        news_ratio = round(latest_news_count / avg20, 3)
                        if news_ratio < cfg.min_daily_news_ratio_vs_20d:
                            warnings.append(
                                f"Low daily news volume: {latest_news_count} vs 20d avg {avg20:.1f} ({news_ratio:.2f}x)."
                            )

    if errors:
        status = "CRITICAL"
    elif warnings:
        status = "WARN"
    else:
        status = "OK"

    report = DataHealthReport(
        checked_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        status=status,
        latest_trade_date=latest_trade_str,
        price_staleness_days=staleness_days,
        latest_news_count=latest_news_count,
        news_ratio_vs_20d=news_ratio,
        sentiment_zscore=round(sent_zscore, 4) if sent_zscore is not None else None,
        missing_rates=missing_rates,
        warnings=warnings,
        errors=errors,
    )

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")

    return report

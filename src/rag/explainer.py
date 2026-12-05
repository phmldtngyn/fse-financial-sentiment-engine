"""Explainability layer on top of FSE news sentiment and semantic retrieval.

Answers: 'Why did today's banking sentiment index S_t move up or down?'
Works deterministically offline from ``news_with_probs.parquet`` (no LLM required)
and exposes an optional hook for LLM narrative synthesis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.optimization.portfolio_optimizer import VN_BANK_TICKERS


@dataclass
class NewsDriverItem:
    """Single news item contributing to daily sentiment movement."""

    text: str
    score: float
    prob_pos: Optional[float] = None
    prob_neg: Optional[float] = None
    published_at: Optional[str] = None
    mentioned_tickers: List[str] = field(default_factory=list)


@dataclass
class SentimentExplanation:
    """Structured explanation of a trading session's sentiment move."""

    trade_date: str
    s_t_today: float
    s_t_prev: Optional[float]
    delta_s_t: Optional[float]
    n_articles: int
    top_positive: List[NewsDriverItem]
    top_negative: List[NewsDriverItem]
    ticker_breakdown: Dict[str, Dict[str, float]]
    summary_text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_tickers(text: str, universe: List[str] = VN_BANK_TICKERS) -> List[str]:
    upper = f" {text.upper()} "
    hits: List[str] = []
    for t in universe:
        if f" {t} " in upper or f"({t})" in upper or f"{t}:" in upper:
            hits.append(t)
    return hits


class SentimentExplainer:
    """Extracts top positive/negative news drivers and per-ticker sentiment breakdown."""

    def __init__(
        self,
        news_probs_path: str | Path = "data/processed/news_with_probs.parquet",
        llm_summarizer: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.news_probs_path = Path(news_probs_path)
        self.llm_summarizer = llm_summarizer

    def _load_news_df(self, news_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if news_df is not None:
            return news_df.copy()
        if not self.news_probs_path.exists():
            raise FileNotFoundError(f"News probability file not found: {self.news_probs_path}")
        if self.news_probs_path.suffix == ".parquet":
            return pd.read_parquet(self.news_probs_path)
        return pd.read_csv(self.news_probs_path)

    def explain_date(
        self,
        target_date: Optional[str] = None,
        top_k: int = 3,
        news_df: Optional[pd.DataFrame] = None,
    ) -> SentimentExplanation:
        """Explain drivers of ``S_t`` on ``target_date`` (defaults to latest available date)."""
        df = self._load_news_df(news_df=news_df)
        date_col = next((c for c in ("trade_date", "date", "published_at") if c in df.columns), None)
        text_col = next((c for c in ("text", "title", "content", "sentence") if c in df.columns), None)
        if date_col is None or text_col is None:
            raise ValueError("News DataFrame must contain a date column and a text/title column.")

        df["_day"] = pd.to_datetime(df[date_col], errors="coerce").dt.date.astype(str)
        df = df[df["_day"] != "NaT"].copy()

        if "score" not in df.columns:
            if {"prob_pos", "prob_neg"}.issubset(df.columns):
                df["score"] = df["prob_pos"].astype(float) - df["prob_neg"].astype(float)
            elif "sentiment_score" in df.columns:
                df["score"] = df["sentiment_score"].astype(float)
            else:
                raise ValueError("News DataFrame must contain 'score' or ('prob_pos', 'prob_neg').")

        available_days = sorted(df["_day"].unique())
        if not available_days:
            raise ValueError("No valid dated news records found.")

        day_str = target_date if (target_date and target_date in available_days) else available_days[-1]
        idx = available_days.index(day_str)
        prev_day_str = available_days[idx - 1] if idx > 0 else None

        day_df = df[df["_day"] == day_str].copy()
        s_today = float(day_df["score"].mean())
        s_prev = float(df[df["_day"] == prev_day_str]["score"].mean()) if prev_day_str else None
        delta = (s_today - s_prev) if s_prev is not None else None

        day_df["_tickers"] = day_df[text_col].astype(str).map(_extract_tickers)

        def _to_items(sub: pd.DataFrame) -> List[NewsDriverItem]:
            items: List[NewsDriverItem] = []
            for _, row in sub.iterrows():
                items.append(
                    NewsDriverItem(
                        text=str(row[text_col])[:300],
                        score=round(float(row["score"]), 4),
                        prob_pos=round(float(row["prob_pos"]), 4) if "prob_pos" in row and pd.notna(row["prob_pos"]) else None,
                        prob_neg=round(float(row["prob_neg"]), 4) if "prob_neg" in row and pd.notna(row["prob_neg"]) else None,
                        published_at=str(row[date_col]),
                        mentioned_tickers=list(row["_tickers"]),
                    )
                )
            return items

        top_pos = _to_items(day_df.sort_values("score", ascending=False).head(top_k))
        top_neg = _to_items(day_df.sort_values("score", ascending=True).head(top_k))

        ticker_scores: Dict[str, List[float]] = {}
        for _, row in day_df.iterrows():
            for t in row["_tickers"]:
                ticker_scores.setdefault(t, []).append(float(row["score"]))

        ticker_breakdown = {
            t: {"mean_score": round(float(np.mean(vals)), 4), "n_mentions": len(vals)}
            for t, vals in sorted(ticker_scores.items(), key=lambda kv: -len(kv[1]))
        }

        direction_txt = "ổn định"
        if delta is not None:
            if delta > 0.05:
                direction_txt = f"tăng {delta:+.3f} so với phiên trước ({prev_day_str})"
            elif delta < -0.05:
                direction_txt = f"giảm {delta:+.3f} so với phiên trước ({prev_day_str})"
            else:
                direction_txt = f"đi ngang ({delta:+.3f}) so với phiên trước ({prev_day_str})"

        lead_driver = (
            top_neg[0].text if (delta is not None and delta < 0 and top_neg)
            else (top_pos[0].text if top_pos else "Không có tin nổi bật.")
        )
        summary = (
            f"Phiên {day_str}: chỉ số cảm xúc S_t = {s_today:+.3f} ({direction_txt}) "
            f"trên {len(day_df)} bản tin. Tin tác động mạnh nhất: \"{lead_driver}\""
        )

        if self.llm_summarizer is not None:
            prompt = (
                f"Tóm tắt ngắn gọn bằng tiếng Việt nguyên nhân biến động S_t={s_today:+.3f} "
                f"(delta={delta}) ngày {day_str} từ các tin chính:\n"
                + "\n".join(f"- [{i.score:+.2f}] {i.text}" for i in (top_pos[:2] + top_neg[:2]))
            )
            try:
                summary = self.llm_summarizer(prompt)
            except Exception:
                pass

        return SentimentExplanation(
            trade_date=day_str,
            s_t_today=round(s_today, 4),
            s_t_prev=round(s_prev, 4) if s_prev is not None else None,
            delta_s_t=round(delta, 4) if delta is not None else None,
            n_articles=int(len(day_df)),
            top_positive=top_pos,
            top_negative=top_neg,
            ticker_breakdown=ticker_breakdown,
            summary_text=summary,
        )

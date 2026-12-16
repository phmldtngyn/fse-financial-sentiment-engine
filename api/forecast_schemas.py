"""Extended Pydantic schemas for FSE Engine API v2 (ANN T+1, VaR 10%, Portfolio, Health)."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ANNLiveForecastResponse(BaseModel):
    sentiment_source: str
    as_of_date: Optional[str] = None
    target_date: Optional[str] = None
    pred_avg_return: float
    pred_direction: str
    pred_log_volume: Optional[float] = None
    pred_sentiment_next: Optional[float] = None
    var_10: Optional[float] = None
    q50: Optional[float] = None
    q90: Optional[float] = None
    sector_portfolio_weight: float = Field(ge=0.0, le=1.0)
    model_version: str = "ann_sliding_window_v4"


class PortfolioAllocationResponse(BaseModel):
    method: str
    sector_gross_exposure: float
    cash_weight: float
    expected_daily_return: float
    expected_daily_vol: float
    expected_cvar_10: float
    turnover: float
    weights: Dict[str, float]
    filtered_out_tickers: List[str] = Field(default_factory=list)


class NewsDriverSchema(BaseModel):
    text: str
    score: float
    prob_pos: Optional[float] = None
    prob_neg: Optional[float] = None
    published_at: Optional[str] = None
    mentioned_tickers: List[str] = Field(default_factory=list)


class ExplainSentimentResponse(BaseModel):
    trade_date: str
    s_t_today: float
    s_t_prev: Optional[float] = None
    delta_s_t: Optional[float] = None
    n_articles: int
    top_positive: List[NewsDriverSchema]
    top_negative: List[NewsDriverSchema]
    ticker_breakdown: Dict[str, Dict[str, float]]
    summary_text: str


class DataHealthResponse(BaseModel):
    checked_at: str
    status: str
    latest_trade_date: Optional[str] = None
    price_staleness_days: Optional[int] = None
    latest_news_count: Optional[int] = None
    news_ratio_vs_20d: Optional[float] = None
    sentiment_zscore: Optional[float] = None
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


class PaperTradingSummaryResponse(BaseModel):
    total_signals: int
    settled_sessions: int
    cumulative_net_return: float
    net_sharpe: float
    hit_rate: float
    var_10_breach_rate: float
    avg_turnover: float

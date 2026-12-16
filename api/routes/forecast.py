"""FastAPI router serving ANN v4 T+1 forecasts, VaR 10%, stock portfolio, explainability & health."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from api.forecast_schemas import (
    ANNLiveForecastResponse,
    DataHealthResponse,
    ExplainSentimentResponse,
    PaperTradingSummaryResponse,
    PortfolioAllocationResponse,
)
from src.monitoring.data_health import run_data_health_check
from src.monitoring.paper_trader import PaperTradingLedger
from src.optimization.portfolio_optimizer import (
    MeanVarianceCVaROptimizer,
    OptimizationConfig,
    SentimentBlackLittermanOptimizer,
)
from src.rag.explainer import SentimentExplainer

router = APIRouter(prefix="/forecast", tags=["Forecast & Portfolio"])

ANN_DIR = Path("data/processed/ann_dynamics")
HEALTH_JSON = Path("data/processed/monitoring/health_status.json")
PAPER_DB = Path("data/processed/paper_trading.db")
TICKER_PRICES_CSV = Path("data/processed/vietstock_price_daily.csv")


def _load_ann_report(source: str) -> dict:
    candidates = [
        ANN_DIR / source / "ann_academic_report.json",
        ANN_DIR / "ann_academic_report.json",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise HTTPException(
            status_code=404,
            detail="ANN report not found. Run scripts/10_ann_sentiment_dynamics.py first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/live", response_model=ANNLiveForecastResponse)
def get_live_ann_forecast(
    source: Literal["model", "gemini"] = Query(default="model"),
) -> ANNLiveForecastResponse:
    """Return latest T+1 ANN forecast, CQR VaR 10%, and sector weight w_t."""
    report = _load_ann_report(source)
    live = report.get("live_forecast") or {}
    if not live:
        raise HTTPException(status_code=404, detail="No live_forecast block in ANN report.")

    pred_ret = float(live.get("pred_avg_return", live.get("avg_return", 0.0)))
    return ANNLiveForecastResponse(
        sentiment_source=source,
        as_of_date=live.get("as_of_date") or live.get("signal_date"),
        target_date=live.get("target_date"),
        pred_avg_return=pred_ret,
        pred_direction="UP" if pred_ret >= 0 else "DOWN",
        pred_log_volume=live.get("pred_log_volume"),
        pred_sentiment_next=live.get("pred_S_t"),
        var_10=live.get("var_10", live.get("q10")),
        q50=live.get("q50"),
        q90=live.get("q90"),
        sector_portfolio_weight=float(live.get("portfolio_weight", live.get("w_t", 0.0))),
        model_version=str(report.get("version", "ann_sliding_window_v4")),
    )


@router.get("/portfolio", response_model=PortfolioAllocationResponse)
def get_stock_portfolio_allocation(
    source: Literal["model", "gemini"] = Query(default="model"),
    method: Literal["black_litterman", "mv_cvar"] = Query(default="black_litterman"),
    min_adv_vnd: float = Query(default=5e9, ge=0.0),
) -> PortfolioAllocationResponse:
    """Compute stock-level allocation across the 26 bank stocks scaled by ANN sector w_t."""
    live = get_live_ann_forecast(source=source)
    if not TICKER_PRICES_CSV.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Ticker daily price file not found: {TICKER_PRICES_CSV}",
        )

    px = pd.read_csv(TICKER_PRICES_CSV)
    dcol = next((c for c in ("trade_date", "date") if c in px.columns), None)
    tcol = next((c for c in ("ticker", "symbol", "code") if c in px.columns), None)
    ccol = next((c for c in ("close", "adj_close", "price") if c in px.columns), None)
    if not (dcol and tcol and ccol):
        raise HTTPException(status_code=422, detail="vietstock_price_daily.csv missing date/ticker/close columns.")

    pivot_px = px.pivot_table(index=dcol, columns=tcol, values=ccol).sort_index()
    rets_window = pivot_px.pct_change().tail(120).dropna(how="all")

    adv_vnd = None
    if "volume" in px.columns:
        px["_val"] = pd.to_numeric(px[ccol], errors="coerce") * pd.to_numeric(px["volume"], errors="coerce")
        adv_vnd = px.groupby(tcol)["_val"].apply(lambda s: float(s.tail(20).mean())).to_dict()

    ticker_sentiment: dict[str, float] = {}
    try:
        exp = SentimentExplainer().explain_date()
        ticker_sentiment = {t: v["mean_score"] for t, v in exp.ticker_breakdown.items()}
    except Exception:
        pass

    cfg = OptimizationConfig(min_adv_vnd=min_adv_vnd)
    if method == "black_litterman":
        alloc = SentimentBlackLittermanOptimizer(cfg).allocate(
            returns_window=rets_window,
            ticker_sentiment=ticker_sentiment,
            sector_exposure=live.sector_portfolio_weight,
            adv_vnd=adv_vnd,
        )
    else:
        alloc = MeanVarianceCVaROptimizer(cfg).allocate(
            returns_window=rets_window,
            ticker_sentiment=ticker_sentiment,
            sector_exposure=live.sector_portfolio_weight,
            adv_vnd=adv_vnd,
        )

    return PortfolioAllocationResponse(**alloc.__dict__)


@router.get("/explain", response_model=ExplainSentimentResponse)
def explain_daily_sentiment(
    trade_date: Optional[str] = Query(default=None),
    top_k: int = Query(default=3, ge=1, le=10),
) -> ExplainSentimentResponse:
    """Return top positive/negative news drivers explaining S_t for a given date."""
    try:
        exp = SentimentExplainer().explain_date(target_date=trade_date, top_k=top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ExplainSentimentResponse(**exp.to_dict())


@router.get("/health", response_model=DataHealthResponse)
def get_pipeline_data_health(refresh: bool = Query(default=False)) -> DataHealthResponse:
    """Return latest pipeline data-health status."""
    if refresh or not HEALTH_JSON.exists():
        rep = run_data_health_check()
        return DataHealthResponse(**rep.__dict__)
    payload = json.loads(HEALTH_JSON.read_text(encoding="utf-8"))
    return DataHealthResponse(**payload)


@router.get("/paper-trading", response_model=PaperTradingSummaryResponse)
def get_paper_trading_summary(
    source: Optional[Literal["model", "gemini"]] = Query(default="model"),
) -> PaperTradingSummaryResponse:
    """Return cumulative live out-of-sample paper-trading KPIs."""
    summary = PaperTradingLedger(db_path=PAPER_DB).get_summary(sentiment_source=source)
    return PaperTradingSummaryResponse(**summary)

"""Streamlit page: Stock-level Bank Portfolio Optimization & VN T+2.5 Execution Simulator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.optimization import (
    ExecutionConfig,
    MeanVarianceCVaROptimizer,
    OptimizationConfig,
    SentimentBlackLittermanOptimizer,
    VNMarketExecutionSimulator,
)
from src.rag.explainer import SentimentExplainer

st.set_page_config(page_title="Stock-Level Portfolio & T+2.5", layout="wide")
st.title("Phân bổ danh mục cấp từng mã ngân hàng & Mô phỏng T+2.5")

TICKER_PRICES_CSV = Path("data/processed/vietstock_price_daily.csv")

method = st.sidebar.selectbox("Phương pháp tối ưu", ["Sentiment Black-Litterman", "Mean-Variance + CVaR 10%"])
sector_w = st.sidebar.slider("Tỷ trọng tổng ngành ngân hàng (w_t từ ANN)", 0.0, 1.0, 0.75, 0.05)
min_adv_bn = st.sidebar.number_input("Thanh khoản tối thiểu (tỷ VND/ngày)", min_value=0.0, value=5.0, step=1.0)
max_w = st.sidebar.slider("Trần tỷ trọng mỗi mã", 0.05, 0.40, 0.20, 0.05)

if not TICKER_PRICES_CSV.exists():
    st.warning(f"Không tìm thấy `{TICKER_PRICES_CSV}`. Hãy chạy `scripts/fetch_price_vietstock.py` trước.")
    st.stop()

px = pd.read_csv(TICKER_PRICES_CSV)
dcol = next((c for c in ("trade_date", "date") if c in px.columns), None)
tcol = next((c for c in ("ticker", "symbol", "code") if c in px.columns), None)
ccol = next((c for c in ("close", "adj_close", "price") if c in px.columns), None)

if not (dcol and tcol and ccol):
    st.error("File giá thiếu cột trade_date/ticker/close.")
    st.stop()

pivot_px = px.pivot_table(index=dcol, columns=tcol, values=ccol).sort_index()
rets = pivot_px.pct_change().dropna(how="all")

adv_vnd = None
if "volume" in px.columns:
    px["_val"] = pd.to_numeric(px[ccol], errors="coerce") * pd.to_numeric(px["volume"], errors="coerce")
    adv_vnd = px.groupby(tcol)["_val"].apply(lambda s: float(s.tail(20).mean())).to_dict()

ticker_sent = {}
try:
    exp = SentimentExplainer().explain_date()
    ticker_sent = {t: v["mean_score"] for t, v in exp.ticker_breakdown.items()}
except Exception:
    pass

cfg = OptimizationConfig(min_adv_vnd=min_adv_bn * 1e9, max_weight_per_ticker=max_w)
if method == "Sentiment Black-Litterman":
    alloc = SentimentBlackLittermanOptimizer(cfg).allocate(
        returns_window=rets.tail(120),
        ticker_sentiment=ticker_sent,
        sector_exposure=sector_w,
        adv_vnd=adv_vnd,
    )
else:
    alloc = MeanVarianceCVaROptimizer(cfg).allocate(
        returns_window=rets.tail(120),
        ticker_sentiment=ticker_sent,
        sector_exposure=sector_w,
        adv_vnd=adv_vnd,
    )

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tổng tỷ trọng cổ phiếu", f"{alloc.sector_gross_exposure:.1%}")
c2.metric("Tiền mặt", f"{alloc.cash_weight:.1%}")
c3.metric("Biến động ngày dự kiến", f"{alloc.expected_daily_vol:.2%}")
c4.metric("CVaR 10% lịch sử", f"{alloc.expected_cvar_10:.2%}")

w_df = pd.DataFrame(
    [{"Mã": k, "Tỷ trọng": v, "Cảm xúc gần nhất": ticker_sent.get(k, 0.0)} for k, v in alloc.weights.items() if v > 1e-4]
).sort_values("Tỷ trọng", ascending=False)

st.subheader("Tỷ trọng phân bổ khuyến nghị")
st.dataframe(w_df, use_container_width=True)
if alloc.filtered_out_tickers:
    st.info(f"Đã lọc bỏ do thanh khoản thấp (< {min_adv_bn:.1f} tỷ/ngày): {', '.join(alloc.filtered_out_tickers)}")

if st.button("Chạy mô phỏng thực thi T+2.5 (60 phiên gần nhất)"):
    sim_rets = rets.tail(60)
    target_df = pd.DataFrame([alloc.weights] * len(sim_rets), index=sim_rets.index)
    rep = VNMarketExecutionSimulator(ExecutionConfig()).simulate(target_df, sim_rets)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tổng lợi suất ròng", f"{rep.total_return:+.2%}")
    m2.metric("Net Sharpe", f"{rep.net_sharpe:.2f}")
    m3.metric("Max Drawdown", f"{rep.max_drawdown:.2%}")
    m4.metric("Lệnh bán bị chặn T+2.5", str(rep.blocked_sell_events_t25))
    st.line_chart(rep.daily_log.set_index("trade_date")["nav_vnd"])

"""Streamlit page: ANN Sliding-Window v4 T+1 Forecast, CQR VaR 10%, and Backtest Charts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ANN v4 Forecast & VaR 10%", layout="wide")
st.title("Dự báo ngắn hạn (T+1), CQR VaR 10% & Tỷ trọng ngành (ANN v4)")

API_BASE = os.getenv("FSE_API_URL", "http://localhost:8000/api/v1")
ANN_DIR = Path("data/processed/ann_dynamics")

source = st.sidebar.selectbox("Nguồn cảm xúc", options=["model", "gemini"], index=0)

# Try live API first, fallback to local JSON report
live_data = None
try:
    resp = httpx.get(f"{API_BASE}/forecast/live", params={"source": source}, timeout=5.0)
    if resp.status_code == 200:
        live_data = resp.json()
except Exception:
    pass

report_candidates = [
    ANN_DIR / source / "ann_academic_report.json",
    ANN_DIR / "ann_academic_report.json",
]
report_path = next((p for p in report_candidates if p.exists()), None)
full_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path else {}

if live_data is None and full_report.get("live_forecast"):
    lf = full_report["live_forecast"]
    pred_ret = float(lf.get("pred_avg_return", lf.get("avg_return", 0.0)))
    live_data = {
        "as_of_date": lf.get("as_of_date") or lf.get("signal_date"),
        "target_date": lf.get("target_date"),
        "pred_avg_return": pred_ret,
        "pred_direction": "UP" if pred_ret >= 0 else "DOWN",
        "var_10": lf.get("var_10", lf.get("q10")),
        "sector_portfolio_weight": float(lf.get("portfolio_weight", lf.get("w_t", 0.0))),
    }

if live_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dự báo lợi suất T+1", f"{live_data['pred_avg_return']:+.2%}", live_data.get("pred_direction"))
    var10 = live_data.get("var_10")
    c2.metric("CQR VaR 10%", f"{var10:+.2%}" if var10 is not None else "N/A")
    c3.metric("Tỷ trọng ngành (w_t)", f"{live_data['sector_portfolio_weight']:.1%}")
    c4.metric("Phiên mục tiêu", str(live_data.get("target_date") or "T+1"))
else:
    st.warning("Chưa có dữ liệu live_forecast. Hãy chạy `python scripts/10_ann_sentiment_dynamics.py`.")

if full_report.get("economic_backtest"):
    st.subheader("Hiệu quả Economic Backtest (Walk-forward)")
    st.json(full_report["economic_backtest"])

plot_dir = ANN_DIR / source if (ANN_DIR / source).exists() else ANN_DIR
pngs = sorted(plot_dir.glob("*.png"))
if pngs:
    st.subheader("Biểu đồ ANN Sliding-Window v4")
    cols = st.columns(2)
    for idx, png in enumerate(pngs):
        cols[idx % 2].image(str(png), caption=png.name, use_container_width=True)

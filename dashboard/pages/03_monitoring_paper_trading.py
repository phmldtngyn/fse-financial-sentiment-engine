"""Streamlit page: Daily Data Health, Sentiment Explainability & Forward Paper-Trading."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.monitoring import PaperTradingLedger, run_data_health_check
from src.rag.explainer import SentimentExplainer

st.set_page_config(page_title="Monitoring & Paper-Trading", layout="wide")
st.title("Giám sát dữ liệu, Giải thích cảm xúc & Paper-Trading thực chiến")

HEALTH_JSON = Path("data/processed/monitoring/health_status.json")
PAPER_DB = Path("data/processed/paper_trading.db")

col_a, col_b = st.columns([1, 1])

with col_a:
    st.subheader("1. Sức khỏe dữ liệu hằng ngày")
    if st.button("Chạy kiểm tra sức khỏe dữ liệu ngay"):
        rep = run_data_health_check()
        health = rep.__dict__
    elif HEALTH_JSON.exists():
        health = json.loads(HEALTH_JSON.read_text(encoding="utf-8"))
    else:
        health = None

    if health:
        st.metric("Trạng thái hệ thống", health["status"], f"Phiên mới nhất: {health.get('latest_trade_date')}")
        if health.get("errors"):
            for e in health["errors"]:
                st.error(e)
        if health.get("warnings"):
            for w in health["warnings"]:
                st.warning(w)
        if not health.get("errors") and not health.get("warnings"):
            st.success("Dữ liệu giá, tin tức và phân phối cảm xúc đang ổn định.")
    else:
        st.info("Chưa có báo cáo health_status.json. Nhấn nút phía trên để kiểm tra.")

with col_b:
    st.subheader("2. Giải thích nguyên nhân biến động S_t")
    try:
        exp = SentimentExplainer().explain_date(top_k=3)
        st.write(exp.summary_text)
        st.markdown("**Tin tích cực nổi bật:**")
        for item in exp.top_positive:
            st.write(f"- `[{item.score:+.2f}]` {item.text}")
        st.markdown("**Tin tiêu cực nổi bật:**")
        for item in exp.top_negative:
            st.write(f"- `[{item.score:+.2f}]` {item.text}")
    except Exception as exc:
        st.info(f"Chưa thể tải giải thích tin tức: {exc}")

st.subheader("3. Nhật ký Paper-Trading (Out-of-Sample thực chiến)")
source = st.selectbox("Nguồn tín hiệu paper-trading", ["model", "gemini"])
ledger = PaperTradingLedger(db_path=PAPER_DB)
summary = ledger.get_summary(sentiment_source=source)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Phiên đã đối chiếu", f"{summary['settled_sessions']} / {summary['total_signals']}")
k2.metric("Lợi suất ròng lũy kế", f"{summary['cumulative_net_return']:+.2%}")
k3.metric("Hit rate thực chiến", f"{summary['hit_rate']:.1%}")
k4.metric("Tỷ lệ vỡ VaR 10%", f"{summary['var_10_breach_rate']:.1%}")

hist_df = ledger.get_history_df(sentiment_source=source)
if not hist_df.empty:
    st.dataframe(hist_df.tail(30), use_container_width=True)
else:
    st.info("Chưa có tín hiệu paper-trading nào được ghi nhận. Hãy chạy `python orchestrator/run_all_v2.py`.")

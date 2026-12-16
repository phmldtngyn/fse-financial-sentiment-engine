"""Unified Report Compiler for FSE Financial Sentiment Engine.

Materializes ALL reports, tables, Web-App JSON payloads, and figures cleanly into
a single top-level ``report/`` directory (peer to ``data/`` and ``checkpoints/``):

  report/
    ├── summary_report.md         (Full executive & academic report with tables + figures)
    ├── webapp_payload.json       (Single unified JSON for Web-App & 1-file upload)
    ├── benchmark_metrics.csv     (Clean CSV table for Excel / Word / LaTeX)
    ├── benchmark_metrics.json    (Structured benchmark payload)
    ├── oos_predictions.csv       (Daily OOS series: realized, pred, VaR 10%, weights, gates)
    ├── live_forecast.md          (Daily T+1 signal summary)
    ├── live_forecast.json        (Daily T+1 structured JSON)
    └── figures/
        ├── 01_equity_curves_oos.png
        ├── 02_model_benchmark_bars.png
        ├── 03_moe_regime_weights.png
        └── 04_var10_tail_risk.png
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.reporting.visualizer import MODEL_LABELS, generate_all_report_figures


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    _atomic_write_text(target, json.dumps(payload, indent=2, ensure_ascii=False))


def build_live_forecast_markdown(live_payload: Dict[str, Any]) -> str:
    lf = live_payload.get("live_forecast") or {}
    lines = [
        f"# Báo cáo Dự báo T+1 — FSE Engine ({live_payload.get('sentiment_source', 'model')})",
        f"- **Ngày chốt dữ liệu (sau 14h45 ATC):** `{lf.get('as_of_date', 'N/A')}`",
        f"- **Ngày giao dịch mục tiêu (T+1):** `{lf.get('target_date', 'N/A')}`",
        f"- **Mô hình tổng hợp chính:** `{lf.get('model_used', 'FSE-MambaFormer')}`",
        "",
        "## Tín hiệu Chính (FSE-MambaFormer)",
        f"- **Dự báo lợi suất ngành (`avg_return`):** `{float(lf.get('pred_avg_return', 0.0))*100:+.3f}%`",
        f"- **Dự báo chỉ số cảm xúc (`S_{{t+1}}`):** `{float(lf.get('pred_S_t', 0.0)):+.4f}`",
        f"- **Dự báo thanh khoản (`log_volume`):** `{float(lf.get('pred_log_volume', 0.0)):.3f}`",
        f"- **Biên rủi ro đuôi Online Adaptive CQR VaR 10%:** `{float(lf.get('var_10', 0.0))*100:.3f}%`",
        f"- **Tỷ trọng phân bổ rổ ngân hàng khuyến nghị (`w_t`):** `{float(lf.get('portfolio_weight', 0.0))*100:.1f}%`",
        "",
        "## Chi tiết từng Kiến trúc Thành phần",
        "| Kiến trúc | Dự báo Lợi suất | VaR 10% | Tỷ trọng w_t | Trọng số cổng MoE |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    gates = lf.get("regime_gate_weights") or {}
    for arch, m in (live_payload.get("per_model_forecasts") or {}).items():
        g_str = f"{float(gates[arch])*100:.1f}%" if arch in gates else "-"
        lines.append(
            f"| **{MODEL_LABELS.get(arch, arch)}** | "
            f"{float(m.get('pred_avg_return', 0.0))*100:+.3f}% | "
            f"{float(m.get('var_10', 0.0))*100:.3f}% | "
            f"{float(m.get('portfolio_weight', 0.0))*100:.1f}% | {g_str} |"
        )
    return "\n".join(lines) + "\n"


def build_summary_report_markdown(
    webapp_payload: Dict[str, Any],
    figures: List[str],
) -> str:
    """Compile the complete top-level ``report/summary_report.md``."""
    lf = webapp_payload.get("live_forecast") or {}
    bench = webapp_payload.get("benchmark") or {}
    metrics = bench.get("metrics") or {}
    gate_avg = bench.get("moe_avg_gate_weights") or {}
    health = webapp_payload.get("data_health") or {}
    ledger = webapp_payload.get("paper_trading_summary") or {}

    lines = [
        "# BÁO CÁO TỔNG HỢP THỰC NGHIỆM & DỰ BÁO — FSE FINANCIAL SENTIMENT ENGINE",
        "",
        f"- **Thời điểm tổng hợp (UTC):** `{webapp_payload.get('updated_at', '')}`",
        f"- **Nguồn cảm xúc chính:** `{webapp_payload.get('sentiment_source', 'model')}` (PhoBERT-base-v2 tinh chỉnh 3 lớp)",
        f"- **Ngày chốt dữ liệu (sau 14h45 ATC):** `{lf.get('as_of_date', 'N/A')}` → **Mục tiêu T+1:** `{lf.get('target_date', 'N/A')}`",
        f"- **Trạng thái Data Health:** `{health.get('status', 'N/A')}` (Warnings: `{len(health.get('warnings', []))}`, Errors: `{len(health.get('errors', []))}`)",
        "",
        "## 1. Bảng Đối chiếu Thực nghiệm Ngoại mẫu (Walk-Forward OOS)",
        "",
        "| Mô hình | RMSE | R² OOS | Hit Rate | VaR 10% Breach | Kupiec *p* | Christ. *p* | Interval Score | Net Sharpe | Max DD | Turnover |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key in ["mambaformer", "transformer", "mamba", "ann", "bilstm", "buy_and_hold"]:
        if key not in metrics:
            continue
        m = metrics[key]
        lines.append(
            f"| **{MODEL_LABELS.get(key, key)}** | "
            f"{m['rmse']:.5f} | {m['r2_oos']:+.4f} | {m['hit_rate']*100:.2f}% | "
            f"{m['var10_breach_rate']*100:.2f}% | {m['kupiec_p']:.4f} | {m['christoffersen_ind_p']:.4f} | "
            f"{m['interval_score']:.5f} | **{m['net_sharpe']:.3f}** | {m['max_drawdown']*100:.2f}% | {m['turnover']:.4f} |"
        )

    if gate_avg:
        lines.extend(["", "## 2. Phân bổ Trọng số Trung bình của Cổng Điều tiết (FSE-MambaFormer)", ""])
        for k, v in gate_avg.items():
            lines.append(f"- **{MODEL_LABELS.get(k, k)}:** `{float(v)*100:.2f}%`")

    lines.extend(["", "## 3. Tín hiệu Dự báo Ngày Kế tiếp (T+1)", ""])
    lines.append(build_live_forecast_markdown(webapp_payload).strip())

    if figures:
        lines.extend(["", "## 4. Biểu đồ Trực quan hóa Thực nghiệm", ""])
        captions = {
            "01_equity_curves_oos.png": "Hình 1. Đường cong vốn tích lũy và mức sụt giảm vốn (Drawdown) ngoại mẫu sau phí 15 bps/chiều.",
            "02_model_benchmark_bars.png": "Hình 2. So sánh 3 nhóm độ đo cốt lõi (Net Sharpe, RMSE, Interval Score) giữa các kiến trúc.",
            "03_portfolio_weights_oos.png": "Hình 3. Diễn biến tỷ trọng phân bổ danh mục động của FSE-MambaFormer so với các mô hình đối chiếu.",
            "04_var10_tail_risk.png": "Hình 4. Kiểm định rủi ro đuôi Online Adaptive CQR VaR 10% trên tập ngoại mẫu.",
        }
        for rel in figures:
            fname = Path(rel).name
            cap = captions.get(fname, fname)
            lines.append(f"![{cap}]({rel})")
            lines.append(f"*{cap}*")
            lines.append("")

    if ledger:
        lines.extend(
            [
                "## 5. Nhật ký Theo dõi Paper-Trading",
                f"- Tổng số tín hiệu đã ghi: `{ledger.get('total_signals', 0)}` | Phiên đã đối soát: `{ledger.get('settled_sessions', 0)}`",
                f"- Lợi suất ròng tích lũy: `{float(ledger.get('cumulative_net_return', 0.0))*100:+.3f}%` | Hit Rate: `{float(ledger.get('hit_rate', 0.0))*100:.2f}%`",
            ]
        )

    return "\n".join(lines) + "\n"


def build_full_report_bundle(
    report_dir: Path | str,
    sentiment_source: str,
    live_payload: Dict[str, Any],
    benchmark_payload: Optional[Dict[str, Any]] = None,
    oos_df: Optional[pd.DataFrame] = None,
    checkpoints_manifest: Optional[Dict[str, Any]] = None,
    data_health: Optional[Dict[str, Any]] = None,
    paper_trading_summary: Optional[Dict[str, Any]] = None,
    tc_bps: float = 15.0,
) -> Dict[str, Any]:
    """Build and atomically save the entire ``report/`` directory."""
    rep = Path(report_dir)
    rep.mkdir(parents=True, exist_ok=True)

    # Load existing benchmark if predict-only mode was invoked
    bench = benchmark_payload
    if not bench and (rep / "benchmark_metrics.json").exists():
        bench = json.loads((rep / "benchmark_metrics.json").read_text(encoding="utf-8"))
    bench = bench or {}

    # Save/load OOS daily series CSV
    oos_csv_path = rep / "oos_predictions.csv"
    if oos_df is not None and not oos_df.empty:
        oos_df.to_csv(oos_csv_path, index=False, encoding="utf-8")
    elif oos_csv_path.exists():
        oos_df = pd.read_csv(oos_csv_path)

    # Save benchmark JSON + clean CSV
    metrics = bench.get("metrics") or {}
    if bench:
        _atomic_write_json(rep / "benchmark_metrics.json", bench)
    if metrics:
        rows = []
        for model_key, vals in metrics.items():
            rows.append({"model": model_key, "label": MODEL_LABELS.get(model_key, model_key), **vals})
        pd.DataFrame(rows).to_csv(rep / "benchmark_metrics.csv", index=False, encoding="utf-8")

    # Save daily live forecast JSON + MD
    _atomic_write_json(rep / "live_forecast.json", live_payload)
    _atomic_write_text(rep / "live_forecast.md", build_live_forecast_markdown(live_payload))

    # Generate all 4 publication-grade PNG charts under report/figures/
    figures = generate_all_report_figures(
        report_dir=rep,
        metrics=metrics,
        oos_df=oos_df,
        tc_bps=tc_bps,
    )

    # Assemble single unified Web-App JSON payload in report/webapp_payload.json
    webapp_payload: Dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "sentiment_source": sentiment_source,
        "live_forecast": live_payload.get("live_forecast") or {},
        "per_model_forecasts": live_payload.get("per_model_forecasts") or {},
        "benchmark": bench,
        "figures": figures,
        "checkpoints": checkpoints_manifest or {},
        "data_health": data_health or {},
        "paper_trading_summary": paper_trading_summary or {},
    }
    _atomic_write_json(rep / "webapp_payload.json", webapp_payload)
    _atomic_write_text(
        rep / "summary_report.md",
        build_summary_report_markdown(webapp_payload, figures=figures),
    )
    return webapp_payload

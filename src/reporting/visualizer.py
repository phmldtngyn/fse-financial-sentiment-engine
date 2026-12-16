"""Publication-Grade Visualization Suite for FSE Financial Sentiment Engine.

Generates 4 clean, high-resolution (300 DPI) academic charts inside ``report/figures/``:
  1. ``01_equity_curves_oos.png``    — Cumulative OOS Equity Curves & Drawdown comparison
  2. ``02_model_benchmark_bars.png`` — 3-panel core metrics comparison (Sharpe/DD, RMSE/Hit, VaR/IS)
  3. ``03_moe_regime_weights.png``   — Dynamic Regime-Gated MoE expert weights over OOS days
  4. ``04_var10_tail_risk.png``      — Realized Returns vs. Online Adaptive CQR VaR 10% defense band
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_LABELS = {
    "ann": "ANN (Lõi)",
    "bilstm": "Bi-LSTM Enc–Dec",
    "transformer": "Transformer",
    "mamba": "Mamba-Lite (S6)",
    "mambaformer": "FSE-MambaFormer",
    "moe": "FSE-RegimeMoE",
    "buy_and_hold": "Buy & Hold",
}

MODEL_COLORS = {
    "ann": "#4B5563",
    "bilstm": "#2563EB",
    "transformer": "#7C3AED",
    "mamba": "#059669",
    "mambaformer": "#9B1C1C",
    "moe": "#B45309",
    "buy_and_hold": "#9CA3AF",
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#D1D5DB",
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E5E7EB",
        }
    )


def plot_equity_and_drawdown(
    oos_df: pd.DataFrame,
    out_path: Path,
    tc_bps: float = 15.0,
) -> Optional[Path]:
    """Chart 1: Cumulative Equity Curve & Drawdown across all models + Buy & Hold."""
    if oos_df.empty or "realized_return" not in oos_df.columns:
        return None

    _apply_clean_style()
    dates = pd.to_datetime(oos_df["trade_date"]) if "trade_date" in oos_df.columns else np.arange(len(oos_df))
    y = oos_df["realized_return"].to_numpy(dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    series_order = ["mambaformer", "transformer", "mamba", "ann", "bilstm", "buy_and_hold"]
    for key in series_order:
        if key == "buy_and_hold":
            w = np.ones_like(y)
            net_r = y
            ls = "--"
            lw = 1.6
        else:
            col = f"w_{key}"
            if col not in oos_df.columns:
                continue
            w = np.clip(oos_df[col].to_numpy(dtype=np.float64), 0.0, 1.0)
            dw = np.abs(np.diff(w, prepend=0.0))
            net_r = w * y - (tc_bps / 10000.0) * dw
            ls = "-"
            lw = 2.6 if key == "mambaformer" else 1.65

        eq = np.cumprod(1.0 + net_r)
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak) / (peak + 1e-12) * 100.0

        label = MODEL_LABELS.get(key, key)
        color = MODEL_COLORS.get(key, "#374151")
        ax1.plot(dates, eq, label=label, color=color, linestyle=ls, linewidth=lw)
        ax2.plot(dates, dd, label=label, color=color, linestyle=ls, linewidth=lw * 0.85)

    ax1.set_title("Đường cong Vốn Tích lũy Ngoại mẫu (OOS — Sau phí 15 bps/chiều)")
    ax1.set_ylabel("Giá trị danh mục (Gốc = 1,0)")
    ax1.legend(loc="upper left", ncol=3, fontsize=9)

    ax2.set_title("Mức sụt giảm vốn tối đa (Drawdown %)")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Ngày giao dịch (OOS)")
    ax2.axhline(0, color="#6B7280", linewidth=0.8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_benchmark_bars(
    metrics: Dict[str, Dict[str, float]],
    out_path: Path,
) -> Optional[Path]:
    """Chart 2: 3-panel bar comparison of Net Sharpe, RMSE, and VaR 10% Interval Score."""
    if not metrics:
        return None

    _apply_clean_style()
    keys = [k for k in ["ann", "bilstm", "transformer", "mamba", "mambaformer", "buy_and_hold"] if k in metrics]
    if not keys:
        return None

    labels = [MODEL_LABELS.get(k, k) for k in keys]
    colors = [MODEL_COLORS.get(k, "#4B5563") for k in keys]
    x = np.arange(len(keys))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))

    # Panel A: Net Sharpe Ratio
    sharpes = [float(metrics[k].get("net_sharpe", 0.0)) for k in keys]
    bars0 = axes[0].bar(x, sharpes, color=colors, width=0.62, edgecolor="#1F2937", linewidth=0.6)
    axes[0].set_title("Hiệu quả Danh mục: Net Sharpe")
    axes[0].set_ylabel("Net Sharpe (Hàng năm hóa)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.8)
    for b, val in zip(bars0, sharpes):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Forecast RMSE
    rmses = [float(metrics[k].get("rmse", 0.0)) for k in keys]
    bars1 = axes[1].bar(x, rmses, color=colors, width=0.62, edgecolor="#1F2937", linewidth=0.6)
    axes[1].set_title("Độ chính xác Dự báo: RMSE (Thấp hơn = Tốt hơn)")
    axes[1].set_ylabel("RMSE lợi suất ngày")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.8)
    for b, val in zip(bars1, rmses):
        axes[1].text(b.get_x() + b.get_width() / 2, val + max(rmses) * 0.015, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)

    # Panel C: Tail Risk — Interval Score (lower is better)
    scores = [float(metrics[k].get("interval_score", 0.0)) for k in keys]
    bars2 = axes[2].bar(x, scores, color=colors, width=0.62, edgecolor="#1F2937", linewidth=0.6)
    axes[2].set_title("Rủi ro Đuôi: Interval Score (Thấp hơn = Tốt hơn)")
    axes[2].set_ylabel("Winkler Interval Score")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=28, ha="right", fontsize=8.8)
    for b, val in zip(bars2, scores):
        axes[2].text(b.get_x() + b.get_width() / 2, val + max(scores) * 0.015, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Đối chiếu 3 Nhóm Độ đo Cốt lõi giữa các Kiến trúc (OOS)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_moe_regime_weights(
    oos_df: pd.DataFrame,
    out_path: Path,
) -> Optional[Path]:
    """Chart 3: Stacked area chart of dynamic Regime-Gated MoE expert weights over OOS."""
    gate_cols = [c for c in oos_df.columns if c.startswith("gate_")]
    if oos_df.empty or not gate_cols:
        return None

    _apply_clean_style()
    dates = pd.to_datetime(oos_df["trade_date"]) if "trade_date" in oos_df.columns else np.arange(len(oos_df))
    experts = [c.replace("gate_", "") for c in gate_cols]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ys = [oos_df[c].to_numpy(dtype=np.float64) * 100.0 for c in gate_cols]
    labels = [MODEL_LABELS.get(e, e) for e in experts]
    colors = [MODEL_COLORS.get(e, "#6B7280") for e in experts]

    ax.stackplot(dates, ys, labels=labels, colors=colors, alpha=0.84)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Trọng số cổng MoE (%)")
    ax.set_xlabel("Ngày giao dịch (OOS)")
    ax.set_title("Biến thiên Trọng số Động của Cổng Điều tiết Chế độ Thị trường (FSE-RegimeMoE)")
    ax.legend(loc="upper right", ncol=len(experts), fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_var10_tail_risk(
    oos_df: pd.DataFrame,
    out_path: Path,
    model_key: str = "moe",
) -> Optional[Path]:
    """Chart 4: Realized daily returns vs Online Adaptive CQR VaR 10% defense band."""
    var_col = f"var10_{model_key}"
    if oos_df.empty or "realized_return" not in oos_df.columns or var_col not in oos_df.columns:
        return None

    _apply_clean_style()
    dates = pd.to_datetime(oos_df["trade_date"]) if "trade_date" in oos_df.columns else np.arange(len(oos_df))
    y = oos_df["realized_return"].to_numpy(dtype=np.float64) * 100.0
    var10 = oos_df[var_col].to_numpy(dtype=np.float64) * 100.0
    breach_mask = y < var10
    breach_pct = float(np.mean(breach_mask) * 100.0)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(dates, y, color="#374151", linewidth=0.9, alpha=0.85, label="Lợi suất thực tế ngành (%)")
    ax.plot(dates, var10, color="#9B1C1C", linewidth=1.8, label=f"Biên phòng thủ Online Adaptive CQR VaR 10%")
    ax.fill_between(dates, var10, np.minimum(var10, y.min() - 0.5), color="#FEE2E2", alpha=0.35)
    ax.scatter(
        dates[breach_mask],
        y[breach_mask],
        color="#DC2626",
        s=26,
        zorder=5,
        label=f"Ngày vượt ngưỡng VaR ({int(breach_mask.sum())}/{len(y)} = {breach_pct:.2f}%)",
    )
    ax.axhline(0, color="#9CA3AF", linewidth=0.7, linestyle=":")
    ax.set_title(f"Kiểm định Rủi ro Đuôi Online Adaptive CQR VaR 10% — {MODEL_LABELS.get(model_key, model_key)}")
    ax.set_ylabel("Lợi suất ngày (%)")
    ax.set_xlabel("Ngày giao dịch (OOS)")
    ax.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path



def plot_portfolio_weights_comparison(
    oos_df: pd.DataFrame,
    out_path: Path,
) -> Optional[Path]:
    """Chart 3: Dynamic portfolio allocation w_t of FSE-MambaFormer vs top baselines."""
    if oos_df.empty:
        return None
    _apply_clean_style()
    dates = pd.to_datetime(oos_df["trade_date"]) if "trade_date" in oos_df.columns else np.arange(len(oos_df))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    plotted = False
    for key in ["mambaformer", "transformer", "mamba", "ann"]:
        col = f"w_{key}"
        if col not in oos_df.columns:
            continue
        w = np.clip(oos_df[col].to_numpy(dtype=np.float64), 0.0, 1.0) * 100.0
        lw = 2.4 if key == "mambaformer" else 1.4
        alpha = 0.95 if key == "mambaformer" else 0.72
        ax.plot(dates, w, label=MODEL_LABELS.get(key, key), color=MODEL_COLORS.get(key, "#374151"), linewidth=lw, alpha=alpha)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_ylim(0, 105)
    ax.set_ylabel("Tỷ trọng cổ phiếu ngân hàng w_t (%)")
    ax.set_xlabel("Ngày giao dịch (OOS)")
    ax.set_title("Diễn biến Tỷ trọng Phân bổ Danh mục Động — FSE-MambaFormer và các Mô hình Đối chiếu")
    ax.legend(loc="lower left", ncol=4, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_report_figures(
    report_dir: Path | str,
    metrics: Dict[str, Dict[str, float]],
    oos_df: Optional[pd.DataFrame] = None,
    tc_bps: float = 15.0,
) -> List[str]:
    """Generate all available charts inside ``report/figures/`` and return relative paths."""
    rep = Path(report_dir)
    fig_dir = rep / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    created: List[str] = []
    if oos_df is not None and not oos_df.empty:
        p1 = plot_equity_and_drawdown(oos_df, fig_dir / "01_equity_curves_oos.png", tc_bps=tc_bps)
        if p1:
            created.append("figures/01_equity_curves_oos.png")
    p2 = plot_benchmark_bars(metrics, fig_dir / "02_model_benchmark_bars.png")
    if p2:
        created.append("figures/02_model_benchmark_bars.png")
    if oos_df is not None and not oos_df.empty:
        p3 = plot_portfolio_weights_comparison(oos_df, fig_dir / "03_portfolio_weights_oos.png")
        if p3:
            created.append("figures/03_portfolio_weights_oos.png")
        primary_key = "mambaformer" if "var10_mambaformer" in oos_df.columns else (
            "transformer" if "var10_transformer" in oos_df.columns else "moe"
        )
        p4 = plot_var10_tail_risk(oos_df, fig_dir / "04_var10_tail_risk.png", model_key=primary_key)
        if p4:
            created.append("figures/04_var10_tail_risk.png")
    return created

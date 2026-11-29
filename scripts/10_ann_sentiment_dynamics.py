# -*- coding: utf-8 -*-
"""
scripts/10_ann_sentiment_dynamics.py
====================================
Entry point chạy toàn bộ pipeline Module ANN Sliding-Window:
  1. Nạp dữ liệu cảm xúc + thanh khoản + lợi suất ngành ngân hàng từ repo.
  2. Chẩn đoán kinh tế lượng chuỗi gốc (ADF Stationarity & Granger Causality).
  3. Quan sát & phân loại mẫu hình tăng/giảm của S_t trong cửa sổ ~1 tuần (W_p = 5 phiên).
  4. Huấn luyện và dự báo Walk-Forward theo Sliding Window (hoặc Expanding Window)
     cho 6 mô hình song song:
       - ANN_Sliding_Full (đề xuất: Dual-Branch Sentiment Pattern + Market Reaction ANN)
       - ANN_No_Sentiment_Pattern (Ablation: bỏ mẫu hình cảm xúc)
       - Ridge_Multivariate (Tuyến tính trên cùng tập đặc trưng)
       - AR_Lag5 (AR(W) + Day-of-Week)
       - Naive_RW (Random Walk)
       - Historical_Mean (Trung bình cửa sổ train)
  5. Chạy bộ kiểm định học thuật đầy đủ (RMSE, MAE, R2_OOS, Theil U1/U2,
     Pesaran-Timmermann, Henriksson-Merton, Diebold-Mariano HLN, Clark-West,
     Mincer-Zarnowitz, Ljung-Box, Jarque-Bera, Economic Backtest, Motif & Yearly breakdown,
     và độ nhạy phản ứng Gradient Sensitivity).
  6. Xuất báo cáo học thuật đầy đủ (ann_academic_report.md + ann_academic_report.json),
     bảng CSV chi tiết và 6 biểu đồ độ phân giải cao.

Cách chạy từ thư mục gốc repo:
    python -m scripts.10_ann_sentiment_dynamics
    python -m scripts.10_ann_sentiment_dynamics --sentiment-source both --train-window 252 --step-size 20
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.analysis.ann_academic_metrics import (
    adf_stationarity_test,
    compute_economic_backtest,
    evaluate_model_suite,
    granger_causality_test,
    significance_stars,
)
from src.models.ann_sentiment_dynamics import (
    SlidingWindowConfig,
    build_weekly_pattern_dataset,
    load_and_prepare_dataset,
    run_sliding_window_experiment,
)


# --------------------------------------------------------------------------- #
# Helpers for formatting & JSON serialization
# --------------------------------------------------------------------------- #
def _fmt(v: Any, digits: int = 4, pct: bool = False) -> str:
    if v is None:
        return "N/A"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(fv):
        return "N/A"
    if pct:
        return f"{fv * 100:.2f}%"
    return f"{fv:.{digits}f}"


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def _df_to_md(df: pd.DataFrame, float_cols: dict[str, tuple[int, bool]] | None = None) -> str:
    if df is None or df.empty:
        return "_(Không có dữ liệu)_"
    float_cols = float_cols or {}
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for col in headers:
            val = row[col]
            if col in float_cols:
                d, pct = float_cols[col]
                cells.append(_fmt(val, digits=d, pct=pct))
            elif isinstance(val, (float, np.floating)):
                cells.append(_fmt(val, digits=4))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Plotting Suite (6 publication-ready figures)
# --------------------------------------------------------------------------- #
def generate_plots(
    out_dir: Path,
    exp: dict[str, Any],
    evals: dict[str, dict[str, Any]],
    motif_df: pd.DataFrame,
    econ: dict[str, Any],
    rolling_window: int = 60,
    source_label: str = "Gemini",
) -> list[str]:
    plt.rcParams.update({
        "figure.dpi": 140,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    dates = pd.to_datetime(exp["oos_dates"])
    targets = ["S_t", "avg_return", "log_volume"]
    target_titles = {
        "S_t": "Chỉ số cảm xúc S_t (T+1)",
        "avg_return": "Lợi suất ngành ngân hàng avg_return (T+1)",
        "log_volume": "Thanh khoản ngành ngân hàng log_volume (T+1)",
    }
    saved: list[str] = []

    # 1. OOS Forecast Trajectories (Actual vs ANN_Sliding_Full vs Ridge)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for j, tname in enumerate(targets):
        ax = axes[j]
        yt = exp["y_true"][:, j]
        yp_ann = exp["preds"]["ANN_Sliding_Full"][:, j]
        yp_rdg = exp["preds"]["Ridge_Multivariate"][:, j]
        ax.plot(dates, yt, label="Thực tế (Actual)", color="#1f2937", lw=1.1, alpha=0.85)
        ax.plot(dates, yp_ann, label="ANN Sliding-Window (Đề xuất)", color="#2563eb", lw=1.2, alpha=0.9)
        ax.plot(dates, yp_rdg, label="Ridge Multivariate (Tuyến tính)", color="#d97706", lw=0.9, ls="--", alpha=0.7)
        ax.set_title(f"{target_titles[tname]} — Nguồn: {source_label}", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p1 = out_dir / "01_oos_forecast_trajectories.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.name)

    # 2. Benchmark Comparison (RMSE & Directional Hit Rate Delta)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    colors = ["#2563eb", "#60a5fa", "#f59e0b", "#10b981", "#9ca3af", "#6b7280"]
    for j, tname in enumerate(targets):
        mt = evals[tname]["metrics_table"]
        models = mt["model"].tolist()
        rmses = mt["rmse"].to_numpy(dtype=float)
        hits = mt["hit_rate_delta"].to_numpy(dtype=float) * 100.0

        ax_r = axes[0, j]
        bars = ax_r.bar(range(len(models)), rmses, color=colors[:len(models)])
        ax_r.set_title(f"RMSE (Thấp hơn = Tốt hơn)\n{tname}", fontsize=10, fontweight="bold")
        ax_r.set_xticks(range(len(models)))
        ax_r.set_xticklabels(models, rotation=32, ha="right", fontsize=8)
        for b, val in zip(bars, rmses):
            if math.isfinite(val):
                ax_r.text(b.get_x() + b.get_width() / 2, val, f"{val:.4f}", ha="center", va="bottom", fontsize=7.5)

        ax_h = axes[1, j]
        bars2 = ax_h.bar(range(len(models)), hits, color=colors[:len(models)])
        ax_h.axhline(50.0, color="#dc2626", ls="--", lw=1.0, label="Ngẫu nhiên 50%")
        ax_h.set_title(f"Directional Hit Rate Δy (%)\n{tname}", fontsize=10, fontweight="bold")
        ax_h.set_xticks(range(len(models)))
        ax_h.set_xticklabels(models, rotation=32, ha="right", fontsize=8)
        ax_h.set_ylim(0, max(75.0, float(np.nanmax(hits)) + 8.0))
        for b, val in zip(bars2, hits):
            if math.isfinite(val):
                ax_h.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle(f"So sánh học thuật 6 mô hình Out-of-Sample ({source_label})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = out_dir / "02_model_benchmark_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2.name)

    # 3. Rolling Window Performance (60-day rolling RMSE ratio ANN/AR & Hit Rate)
    rw = max(15, min(rolling_window, len(dates) // 2))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for j, (tname, col) in enumerate([("S_t", "#2563eb"), ("avg_return", "#059669"), ("log_volume", "#d97706")]):
        yt = pd.Series(exp["y_true"][:, j], index=dates)
        ypr = pd.Series(exp["y_prev"][:, j], index=dates)
        ya = pd.Series(exp["preds"]["ANN_Sliding_Full"][:, j], index=dates)
        yar = pd.Series(exp["preds"]["AR_Lag5"][:, j], index=dates)
        rmse_ann = np.sqrt(((yt - ya) ** 2).rolling(rw).mean())
        rmse_ar = np.sqrt(((yt - yar) ** 2).rolling(rw).mean())
        ratio = rmse_ann / (rmse_ar + 1e-12)
        axes[0].plot(dates, ratio, label=f"{tname} (ANN / AR5)", color=col, lw=1.3)

        hit_roll = (((yt - ypr) > 0) == ((ya - ypr) > 0)).astype(float).rolling(rw).mean() * 100.0
        axes[1].plot(dates, hit_roll, label=f"{tname} ANN Hit%", color=col, lw=1.3)

    axes[0].axhline(1.0, color="#dc2626", ls="--", lw=1.0, label="Ngưỡng hòa (1.0)")
    axes[0].set_title(f"Tỷ số RMSE trượt {rw} phiên (ANN / AR5 — dưới 1.0 là ANN vượt trội)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[1].axhline(50.0, color="#dc2626", ls="--", lw=1.0, label="Ngẫu nhiên 50%")
    axes[1].set_title(f"Tỷ lệ dự báo đúng chiều trượt {rw} phiên của ANN (%)", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p3 = out_dir / "03_rolling_window_performance.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3.name)

    # 4. 1-Week Sentiment Motif Reactions
    if not motif_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        x = np.arange(len(motif_df))
        labels = motif_df["motif"].tolist()
        w = 0.36
        pairs = [
            ("actual_next_S_t", "pred_next_S_t", "Cảm xúc ngày tiếp theo S_{t+1}"),
            ("actual_next_ret_bps", "pred_next_ret_bps", "Lợi suất ngân hàng T+1 (bps)"),
            ("actual_next_dliq", "pred_next_dliq", "Biến động thanh khoản Δlog_vol T+1"),
        ]
        for ax, (ca, cp, title) in zip(axes, pairs):
            ax.bar(x - w / 2, motif_df[ca], width=w, label="Thực tế", color="#1f2937")
            ax.bar(x + w / 2, motif_df[cp], width=w, label="ANN dự báo", color="#2563eb")
            ax.axhline(0.0, color="#6b7280", lw=0.8)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
            ax.legend(fontsize=8)
        fig.suptitle(f"Phản ứng ngày T+1 theo từng mẫu hình cảm xúc 1 tuần ({source_label})", fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p4 = out_dir / "04_sentiment_motif_reactions.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4.name)

    # 5. ANN Reaction Sensitivity (Top 12 features by mean |gradient|)
    sens_df = exp["sensitivity"].copy()
    sens_df["total_imp"] = sens_df["abs_grad_S_t"] + sens_df["abs_grad_avg_return"] + sens_df["abs_grad_log_volume"]
    top_s = sens_df.sort_values("total_imp", ascending=False).head(12)
    mat = top_s[["signed_grad_S_t", "signed_grad_avg_return", "signed_grad_log_volume"]].to_numpy()
    vmax = float(np.nanmax(np.abs(mat))) + 1e-9

    fig, ax = plt.subplots(figsize=(9, 5.8))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(range(len(top_s)))
    ax.set_yticklabels([f"{f} [{g[:4]}]" for f, g in zip(top_s["feature"], top_s["group"])], fontsize=8.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["∂S_{t+1}/∂x", "∂Return_{t+1}/∂x", "∂LogVol_{t+1}/∂x"], fontsize=9.5, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=8, color="#111827")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Độ nhạy có dấu (Mean Signed Gradient)")
    ax.set_title(f"Ma trận độ nhạy phản ứng ANN — Top 12 đặc trưng ({source_label})", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p5 = out_dir / "05_ann_reaction_sensitivity.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5.name)

    # 6. Economic Value Equity Curve
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(dates, econ["equity_long_short"], label="ANN Long-Short (net phí)", color="#2563eb", lw=1.6)
    ax.plot(dates, econ["equity_long_only"], label="ANN Long-Only (net phí)", color="#059669", lw=1.5)
    ax.plot(dates, econ["equity_buy_and_hold"], label="Buy & Hold Ngành Ngân hàng", color="#6b7280", lw=1.2, ls="--")
    ax.axhline(1.0, color="#9ca3af", lw=0.8)
    ax.set_title(f"Đường cong vốn Backtest OOS từ tín hiệu ANN ({source_label})", fontsize=11, fontweight="bold")
    ax.set_ylabel("Giá trị danh mục (Khởi đầu = 1.0)")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    p6 = out_dir / "06_economic_backtest_equity.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6.name)

    return saved


# --------------------------------------------------------------------------- #
# Single Source Runner & Academic Report Builder
# --------------------------------------------------------------------------- #
def run_for_source(
    source_name: str,
    cfg_raw: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = cfg_raw.get("data", {})
    pat_cfg = cfg_raw.get("pattern_observation", {})
    sw_cfg = cfg_raw.get("sliding_window", {})
    ann_cfg = cfg_raw.get("ann_model", {})
    eval_cfg = cfg_raw.get("academic_evaluation", {})

    df, meta = load_and_prepare_dataset(
        repo_root=REPO_ROOT,
        input_path=args.input,
        sentiment_source=source_name,
        candidate_paths=data_cfg.get("candidate_paths"),
    )

    pattern_window = args.pattern_window or int(pat_cfg.get("window_days", 5))
    flat_threshold = float(pat_cfg.get("flat_threshold", 0.02))
    include_range = bool(pat_cfg.get("include_range", True))

    # 1. Pre-modeling econometric diagnostics (ADF + Granger)
    adf_rows = []
    for col in ("S_t", "avg_return", "log_volume"):
        res = adf_stationarity_test(df[col].to_numpy(dtype=float), max_lags=5)
        adf_rows.append({"series": col, **res})
    adf_df = pd.DataFrame(adf_rows)

    granger_max_lag = int(eval_cfg.get("granger_max_lag", 5))
    granger_pairs = [
        ("S_t", "avg_return"),
        ("S_t", "log_volume"),
        ("avg_return", "S_t"),
        ("log_volume", "S_t"),
        ("log_volume", "avg_return"),
        ("avg_return", "log_volume"),
    ]
    granger_rows = []
    for c_col, e_col in granger_pairs:
        g = granger_causality_test(df[c_col].to_numpy(dtype=float), df[e_col].to_numpy(dtype=float), max_lag=granger_max_lag)
        granger_rows.append({
            "direction": f"{c_col} -> {e_col}",
            "best_lag": g["best_lag"],
            "f_stat": g["best_f"],
            "p_value": g["best_p"],
            "sig": significance_stars(g["best_p"]),
        })
    granger_df = pd.DataFrame(granger_rows)

    # 2. Build 1-week sentiment pattern dataset
    dataset = build_weekly_pattern_dataset(
        df=df,
        pattern_window=pattern_window,
        flat_threshold=flat_threshold,
        include_range=include_range,
    )

    # 3. Sliding-window ANN experiment
    epochs = args.epochs or int(ann_cfg.get("epochs", 80))
    warm_epochs = int(ann_cfg.get("warm_start_epochs", 30))
    if args.quick:
        epochs = min(epochs, 25)
        warm_epochs = min(warm_epochs, 12)

    s_cfg = SlidingWindowConfig(
        window_mode=args.window_mode or str(sw_cfg.get("window_mode", "sliding")),
        train_window=args.train_window or int(sw_cfg.get("train_window", 252)),
        val_ratio=float(sw_cfg.get("val_ratio", 0.15)),
        step_size=args.step_size or int(sw_cfg.get("step_size", 20)),
        test_size=args.test_size or int(sw_cfg.get("test_size", 400)),
        warm_start=bool(sw_cfg.get("warm_start", True)),
        backend=args.backend or str(ann_cfg.get("backend", "auto")),
        pattern_latent_dim=int(ann_cfg.get("pattern_latent_dim", 16)),
        market_latent_dim=int(ann_cfg.get("market_latent_dim", 32)),
        hidden_dims=list(ann_cfg.get("hidden_dims", [64, 32])),
        dropout=float(ann_cfg.get("dropout", 0.20)),
        learning_rate=float(ann_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(ann_cfg.get("weight_decay", 1e-3)),
        epochs=epochs,
        warm_start_epochs=warm_epochs,
        batch_size=int(ann_cfg.get("batch_size", 32)),
        early_stopping_patience=int(ann_cfg.get("early_stopping_patience", 12)),
        grad_clip_norm=float(ann_cfg.get("grad_clip_norm", 1.0)),
        loss_weights=list(ann_cfg.get("loss_weights", [1.0, 1.5, 1.0])),
        seed=int(ann_cfg.get("seed", 42)),
    )

    exp = run_sliding_window_experiment(dataset, s_cfg, verbose=True)

    # 4. Evaluate academic metrics for all 3 targets
    dm_h = int(eval_cfg.get("dm_horizon", 1))
    lb_lags = list(eval_cfg.get("ljung_box_lags", [5, 10]))
    evals: dict[str, dict[str, Any]] = {}
    for j, tname in enumerate(dataset.target_names):
        preds_t = {m: arr[:, j] for m, arr in exp["preds"].items()}
        evals[tname] = evaluate_model_suite(
            y_true=exp["y_true"][:, j],
            preds_by_model=preds_t,
            y_prev=exp["y_prev"][:, j],
            y_train_mean=exp["train_means"][:, j],
            primary_model="ANN_Sliding_Full",
            dm_horizon=dm_h,
            ljung_box_lags=lb_lags,
        )

    # 5. 1-Week Motif Reaction Breakdown (OOS)
    oos_df = pd.DataFrame({
        "date": pd.to_datetime(exp["oos_dates"]),
        "obs_date": pd.to_datetime(exp["oos_obs_dates"]),
        "motif": exp["oos_motifs"],
        "actual_S_t": exp["y_true"][:, 0],
        "prev_S_t": exp["y_prev"][:, 0],
        "pred_ANN_S_t": exp["preds"]["ANN_Sliding_Full"][:, 0],
        "actual_avg_return": exp["y_true"][:, 1],
        "prev_avg_return": exp["y_prev"][:, 1],
        "pred_ANN_avg_return": exp["preds"]["ANN_Sliding_Full"][:, 1],
        "actual_log_volume": exp["y_true"][:, 2],
        "prev_log_volume": exp["y_prev"][:, 2],
        "pred_ANN_log_volume": exp["preds"]["ANN_Sliding_Full"][:, 2],
    })
    for m_name in ("ANN_No_Sentiment_Pattern", "Ridge_Multivariate", "AR_Lag5"):
        oos_df[f"pred_{m_name}_S_t"] = exp["preds"][m_name][:, 0]
        oos_df[f"pred_{m_name}_avg_return"] = exp["preds"][m_name][:, 1]
        oos_df[f"pred_{m_name}_log_volume"] = exp["preds"][m_name][:, 2]

    motif_rows = []
    for motif, grp in oos_df.groupby("motif"):
        motif_rows.append({
            "motif": motif,
            "count": int(len(grp)),
            "share": len(grp) / len(oos_df),
            "actual_next_S_t": float(grp["actual_S_t"].mean()),
            "pred_next_S_t": float(grp["pred_ANN_S_t"].mean()),
            "actual_next_ret_bps": float(grp["actual_avg_return"].mean() * 10000.0),
            "pred_next_ret_bps": float(grp["pred_ANN_avg_return"].mean() * 10000.0),
            "actual_next_dliq": float((grp["actual_log_volume"] - grp["prev_log_volume"]).mean()),
            "pred_next_dliq": float((grp["pred_ANN_log_volume"] - grp["prev_log_volume"]).mean()),
            "ret_hit_rate": float(np.mean((grp["actual_avg_return"] >= 0) == (grp["pred_ANN_avg_return"] >= 0))),
        })
    motif_df = pd.DataFrame(motif_rows).sort_values("count", ascending=False).reset_index(drop=True)

    # 6. Yearly OOS Stability Table
    oos_df["year"] = oos_df["date"].dt.year
    yearly_rows = []
    for yr, grp in oos_df.groupby("year"):
        yearly_rows.append({
            "year": int(yr),
            "n_days": int(len(grp)),
            "rmse_S_t": float(np.sqrt(np.mean((grp["actual_S_t"] - grp["pred_ANN_S_t"]) ** 2))),
            "hit_dS_t": float(np.mean(((grp["actual_S_t"] - grp["prev_S_t"]) > 0) == ((grp["pred_ANN_S_t"] - grp["prev_S_t"]) > 0))),
            "rmse_return": float(np.sqrt(np.mean((grp["actual_avg_return"] - grp["pred_ANN_avg_return"]) ** 2))),
            "hit_return": float(np.mean((grp["actual_avg_return"] >= 0) == (grp["pred_ANN_avg_return"] >= 0))),
            "rmse_log_vol": float(np.sqrt(np.mean((grp["actual_log_volume"] - grp["pred_ANN_log_volume"]) ** 2))),
        })
    yearly_df = pd.DataFrame(yearly_rows)

    # 7. Economic Backtest (Banking Return)
    tc_bps = float(eval_cfg.get("transaction_cost_bps", 15.0))
    econ = compute_economic_backtest(
        actual_returns=exp["y_true"][:, 1],
        pred_returns=exp["preds"]["ANN_Sliding_Full"][:, 1],
        transaction_cost_bps=tc_bps,
    )
    econ_table = pd.DataFrame([
        {"strategy": "ANN Long-Short (net phí)", **econ["long_short"]},
        {"strategy": "ANN Long-Only (net phí)", **econ["long_only"]},
        {"strategy": "Buy & Hold Ngân hàng", **econ["buy_and_hold"]},
    ])

    # 8. Save CSV artifacts
    oos_df.to_csv(out_dir / "oos_predictions.csv", index=False, encoding="utf-8-sig")
    exp["window_logs"].to_csv(out_dir / "sliding_window_logs.csv", index=False, encoding="utf-8-sig")
    exp["sensitivity"].to_csv(out_dir / "ann_reaction_sensitivity.csv", index=False, encoding="utf-8-sig")
    motif_df.to_csv(out_dir / "weekly_motif_reactions.csv", index=False, encoding="utf-8-sig")
    yearly_df.to_csv(out_dir / "yearly_oos_stability.csv", index=False, encoding="utf-8-sig")
    adf_df.to_csv(out_dir / "adf_stationarity.csv", index=False, encoding="utf-8-sig")
    granger_df.to_csv(out_dir / "granger_causality.csv", index=False, encoding="utf-8-sig")
    econ_table.to_csv(out_dir / "economic_backtest.csv", index=False, encoding="utf-8-sig")
    for tname, ev in evals.items():
        ev["metrics_table"].to_csv(out_dir / f"metrics_{tname}.csv", index=False, encoding="utf-8-sig")
        ev["pairwise_tests"].to_csv(out_dir / f"pairwise_tests_{tname}.csv", index=False, encoding="utf-8-sig")

    # 9. Generate 6 plots
    plots = generate_plots(
        out_dir=out_dir,
        exp=exp,
        evals=evals,
        motif_df=motif_df,
        econ=econ,
        rolling_window=int(eval_cfg.get("rolling_eval_window", 60)),
        source_label=source_name.upper(),
    )

    # 10. Build Full Academic Report (Markdown + JSON)
    sens_top = exp["sensitivity"].copy()
    sens_top["total_abs_grad"] = sens_top["abs_grad_S_t"] + sens_top["abs_grad_avg_return"] + sens_top["abs_grad_log_volume"]
    sens_top = sens_top.sort_values("total_abs_grad", ascending=False).head(15)

    md_lines = [
        f"# Báo cáo Kiểm định Học thuật — ANN Sliding-Window Sentiment Dynamics ({source_name.upper()})",
        "",
        f"- **Thời điểm chạy:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Tệp dữ liệu nguồn:** `{meta['source_file']}`",
        f"- **Nguồn chỉ số cảm xúc:** `{source_name}` (cột `{meta['sentiment_column_used']}`)",
        f"- **Khoảng thời gian dữ liệu:** `{meta['date_start']}` đến `{meta['date_end']}` (`N = {meta['n_rows']}` phiên giao dịch)",
        f"- **Cửa sổ mẫu hình cảm xúc:** `{pattern_window}` phiên (~1 tuần giao dịch)",
        f"- **Cơ chế cập nhật thời gian:** `{s_cfg.window_mode}` | `train_window = {s_cfg.train_window}` phiên | `step_size = {s_cfg.step_size}` phiên | `warm_start = {s_cfg.warm_start}`",
        f"- **Tập kiểm định Out-of-Sample (OOS):** `{len(oos_df)}` phiên (`{oos_df['date'].min().date()}` → `{oos_df['date'].max().date()}`), tổng `{len(exp['window_logs'])}` cửa sổ tái huấn luyện",
        f"- **Backend ANN:** `{exp['backend']}` | Kiến trúc: Dual-Branch Coupled ANN (`pattern_latent={s_cfg.pattern_latent_dim}`, `market_latent={s_cfg.market_latent_dim}`, `hidden={s_cfg.hidden_dims}`, `dropout={s_cfg.dropout}`)",
        "",
        "> **Quy ước mức ý nghĩa thống kê:** `*** p < 0.01`, `** p < 0.05`, `* p < 0.10`. Toàn bộ chuẩn hóa (StandardScaler), trích xuất mẫu hình và Early Stopping đều tuân thủ nghiêm ngặt tính nhân quả (zero lookahead bias).",
        "",
        "## 1. Dự báo sống cho ngày giao dịch kế tiếp (T+1)",
        "",
        f"- **Ngày quan sát gần nhất (`T`):** `{exp['live_forecast']['last_observed_date']}`",
        f"- **Mẫu hình cảm xúc 1 tuần hiện tại:** `{exp['live_forecast']['observed_weekly_motif']}`",
        f"- **Dự báo `S_{{T+1}}`:** `{exp['live_forecast']['pred_next_S_t']:+.4f}`",
        f"- **Dự báo lợi suất ngành ngân hàng `avg_return_{{T+1}}`:** `{exp['live_forecast']['pred_next_avg_return'] * 100:+.4f}%` (`{exp['live_forecast']['pred_next_avg_return'] * 10000:+.2f}` bps)",
        f"- **Dự báo thanh khoản `log_volume_{{T+1}}`:** `{exp['live_forecast']['pred_next_log_volume']:.4f}`",
        "",
        "## 2. Chẩn đoán kinh tế lượng chuỗi gốc (ADF Stationarity & Granger Causality)",
        "",
        "### 2.1. Kiểm định tính dừng Augmented Dickey–Fuller (ADF)",
        "",
        _df_to_md(adf_df, {"adf_stat": (4, False)}),
        "",
        f"### 2.2. Kiểm định nhân quả Granger song biến (lags 1..{granger_max_lag})",
        "",
        _df_to_md(granger_df, {"f_stat": (4, False), "p_value": (4, False)}),
        "",
    ]

    sec_num = 3
    for tname, label_vi in [
        ("S_t", "Chỉ số cảm xúc S_t (T+1)"),
        ("avg_return", "Lợi suất ngành ngân hàng avg_return (T+1)"),
        ("log_volume", "Thanh khoản ngành ngân hàng log_volume (T+1)"),
    ]:
        mt = evals[tname]["metrics_table"]
        pw = evals[tname]["pairwise_tests"]

        mt_point = mt[["model", "n", "rmse", "mae", "r2_oos", "theil_u1", "theil_u2", "pearson_r", "spearman_rho"]].copy()
        mt_dir = mt[["model", "hit_rate_level", "hit_rate_delta", "f1_macro_dir", "pt_stat", "pt_pvalue", "hm_skill", "hm_pvalue"]].copy()
        mt_diag = mt[["model", "mz_alpha", "mz_beta", "mz_pvalue", f"lb_p_lag{lb_lags[0]}", f"lb_p_lag{lb_lags[-1]}", "jb_pvalue", "skewness", "excess_kurtosis"]].copy()

        md_lines += [
            f"## {sec_num}. Kết quả kiểm định học thuật — Biến mục tiêu: {label_vi}",
            "",
            f"### {sec_num}.1. Độ chính xác điểm (Point Forecast Accuracy)",
            "",
            _df_to_md(mt_point, {
                "n": (0, False), "rmse": (5, False), "mae": (5, False),
                "r2_oos": (4, False), "theil_u1": (4, False), "theil_u2": (4, False),
                "pearson_r": (4, False), "spearman_rho": (4, False),
            }),
            "",
            f"### {sec_num}.2. Độ chính xác xu hướng & Kiểm định định thời (Pesaran–Timmermann & Henriksson–Merton)",
            "",
            _df_to_md(mt_dir, {
                "hit_rate_level": (2, True), "hit_rate_delta": (2, True), "f1_macro_dir": (4, False),
                "pt_stat": (3, False), "pt_pvalue": (4, False), "hm_skill": (4, False), "hm_pvalue": (4, False),
            }),
            "",
            f"### {sec_num}.3. Kiểm định so sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)",
            "",
            "_(DM > 0 & p < 0.05 hoặc CW > 0 & p < 0.05 cho thấy `ANN_Sliding_Full` vượt trội hơn benchmark có ý nghĩa thống kê)_",
            "",
            _df_to_md(pw, {
                "dm_mse_stat": (3, False), "dm_mse_pvalue": (4, False),
                "dm_mae_stat": (3, False), "dm_mae_pvalue": (4, False),
                "cw_stat": (3, False), "cw_pvalue": (4, False),
            }),
            "",
            f"### {sec_num}.4. Chẩn đoán hiệu quả dự báo & phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)",
            "",
            _df_to_md(mt_diag, {
                "mz_alpha": (4, False), "mz_beta": (4, False), "mz_pvalue": (4, False),
                f"lb_p_lag{lb_lags[0]}": (4, False), f"lb_p_lag{lb_lags[-1]}": (4, False),
                "jb_pvalue": (4, False), "skewness": (3, False), "excess_kurtosis": (3, False),
            }),
            "",
        ]
        sec_num += 1

    md_lines += [
        f"## {sec_num}. Phân tích mẫu hình cảm xúc 1 tuần (Weekly Motif Reactions — OOS)",
        "",
        _df_to_md(motif_df, {
            "share": (2, True), "actual_next_S_t": (4, False), "pred_next_S_t": (4, False),
            "actual_next_ret_bps": (2, False), "pred_next_ret_bps": (2, False),
            "actual_next_dliq": (4, False), "pred_next_dliq": (4, False), "ret_hit_rate": (2, True),
        }),
        "",
        f"## {sec_num + 1}. Ma trận độ nhạy phản ứng ANN (Top 15 đặc trưng theo |∂ŷ/∂x|)",
        "",
        _df_to_md(
            sens_top[["feature", "group", "signed_grad_S_t", "signed_grad_avg_return", "signed_grad_log_volume", "total_abs_grad"]],
            {
                "signed_grad_S_t": (4, False),
                "signed_grad_avg_return": (4, False),
                "signed_grad_log_volume": (4, False),
                "total_abs_grad": (4, False),
            },
        ),
        "",
        f"## {sec_num + 2}. Đánh giá giá trị kinh tế (Economic Backtest — Phí giao dịch {tc_bps:.1f} bps/chiều)",
        "",
        _df_to_md(econ_table, {
            "cum_return": (2, True), "ann_return": (2, True), "ann_vol": (2, True),
            "sharpe": (3, False), "sortino": (3, False), "max_drawdown": (2, True),
            "calmar": (3, False), "win_rate": (2, True), "profit_factor": (3, False),
            "avg_daily_turnover": (3, False),
        }),
        "",
        f"## {sec_num + 3}. Độ ổn định Out-of-Sample theo từng năm",
        "",
        _df_to_md(yearly_df, {
            "rmse_S_t": (4, False), "hit_dS_t": (2, True),
            "rmse_return": (5, False), "hit_return": (2, True), "rmse_log_vol": (4, False),
        }),
        "",
        f"## {sec_num + 4}. Danh sách biểu đồ trực quan đã xuất",
        "",
    ]
    for p in plots:
        md_lines.append(f"- `{p}`")

    md_path = out_dir / "ann_academic_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    report_json = {
        "meta": meta,
        "config": {
            "pattern_window": pattern_window,
            "window_mode": s_cfg.window_mode,
            "train_window": s_cfg.train_window,
            "step_size": s_cfg.step_size,
            "test_size": len(oos_df),
            "backend": exp["backend"],
            "n_windows": len(exp["window_logs"]),
        },
        "live_forecast": exp["live_forecast"],
        "adf_stationarity": adf_df.to_dict(orient="records"),
        "granger_causality": granger_df.to_dict(orient="records"),
        "targets": {
            tname: {
                "metrics": ev["metrics_table"].to_dict(orient="records"),
                "pairwise_tests": ev["pairwise_tests"].to_dict(orient="records"),
            }
            for tname, ev in evals.items()
        },
        "motif_reactions": motif_df.to_dict(orient="records"),
        "top_sensitivity": sens_top.to_dict(orient="records"),
        "economic_backtest": {
            "transaction_cost_bps": tc_bps,
            "long_short": econ["long_short"],
            "long_only": econ["long_only"],
            "buy_and_hold": econ["buy_and_hold"],
        },
        "yearly_stability": yearly_df.to_dict(orient="records"),
        "plots": plots,
    }
    json_path = out_dir / "ann_academic_report.json"
    json_path.write_text(json.dumps(_clean_json(report_json), ensure_ascii=False, indent=2), encoding="utf-8")

    # In tóm tắt ngắn gọn ra terminal
    print("\n" + "=" * 72)
    print(f"HOÀN TẤT KIỂM ĐỊNH HỌC THUẬT ANN SLIDING-WINDOW ({source_name.upper()})")
    print("=" * 72)
    for tname in ("S_t", "avg_return", "log_volume"):
        mt = evals[tname]["metrics_table"]
        row_ann = mt[mt["model"] == "ANN_Sliding_Full"].iloc[0]
        row_ar = mt[mt["model"] == "AR_Lag5"].iloc[0]
        print(
            f"  [{tname:10s}] ANN RMSE={row_ann['rmse']:.5f} (AR5={row_ar['rmse']:.5f}) | "
            f"R2_OOS={row_ann['r2_oos']:+.4f} | Hit(Δ)={row_ann['hit_rate_delta']:.2%} | "
            f"PT p={row_ann['pt_pvalue']:.4f}"
        )
    print(f"  [Backtest ] ANN Long-Only Sharpe={econ['long_only']['sharpe']:.3f} | "
          f"Long-Short Sharpe={econ['long_short']['sharpe']:.3f} | "
          f"B&H Sharpe={econ['buy_and_hold']['sharpe']:.3f}")
    print(f"  [Báo cáo  ] {md_path}")
    print(f"  [JSON     ] {json_path}")
    return report_json


def main() -> int:
    ap = argparse.ArgumentParser(description="FSE Module 10: ANN Sliding-Window Sentiment Pattern & Banking Reaction Dynamics")
    ap.add_argument("--config", default="config/ann_dynamics.yaml", help="Đường dẫn tệp YAML cấu hình")
    ap.add_argument("--input", default=None, help="Đường dẫn dữ liệu CSV/Parquet (mặc định tự tìm trong repo)")
    ap.add_argument("--sentiment-source", choices=["gemini", "model", "both"], default=None, help="Nguồn S_t")
    ap.add_argument("--pattern-window", type=int, default=None, help="Số phiên quan sát mẫu hình (~1 tuần = 5)")
    ap.add_argument("--train-window", type=int, default=None, help="Độ dài cửa sổ trượt lịch sử (mặc định 252)")
    ap.add_argument("--step-size", type=int, default=None, help="Số phiên giữa mỗi lần cập nhật trượt (mặc định 20)")
    ap.add_argument("--test-size", type=int, default=None, help="Số phiên OOS cuối chuỗi (mặc định 400)")
    ap.add_argument("--window-mode", choices=["sliding", "expanding"], default=None)
    ap.add_argument("--epochs", type=int, default=None, help="Số epoch tối đa mỗi cửa sổ")
    ap.add_argument("--backend", choices=["auto", "torch", "numpy"], default=None)
    ap.add_argument("--outdir", default=None, help="Thư mục xuất báo cáo")
    ap.add_argument("--quick", action="store_true", help="Chế độ chạy nhanh kiểm thử (giảm số epoch)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    src_opt = args.sentiment_source or cfg_raw.get("data", {}).get("sentiment_source", "gemini")
    base_out = Path(args.outdir) if args.outdir else (REPO_ROOT / cfg_raw.get("output", {}).get("base_dir", "data/processed/ann_dynamics"))

    sources = ["gemini", "model"] if src_opt == "both" else [src_opt]
    for src in sources:
        sub_out = base_out / src if len(sources) > 1 else base_out
        run_for_source(src, cfg_raw, args, sub_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

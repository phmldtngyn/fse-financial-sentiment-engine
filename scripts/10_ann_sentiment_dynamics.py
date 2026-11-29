# -*- coding: utf-8 -*-
"""
scripts/10_ann_sentiment_dynamics.py (v4 — 1-Step Net-of-Cost + Regime Gate + CQR + DSR)
========================================================================================
Pipeline đầy đủ v4 tích hợp 3 mũi nhọn nghiên cứu 2025–2026:
  1. Volatility-Regime Gated Mixture (MDPI Risks 2026; Guo & Hauptmann 2025)
  2. 1-Step End-to-End Net-of-Cost Portfolio Weight Head (AFA / Journal of Finance 2025)
  3. Conformalized Quantile Regression (CQR, Romano et al. 2019) cho VaR 10%
  4. Deflated Sharpe Ratio (DSR, Bailey & Lopez de Prado 2014) + MCS (Hansen 2011)
     + Bank Group Behavioral Dispersion (Quốc doanh Big 4 vs TMCP Tư nhân).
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
from scipy import stats
import yaml

from src.analysis.ann_academic_metrics import (
    _eval_position_series,
    adf_stationarity_test,
    compute_economic_backtest,
    evaluate_model_suite,
    evaluate_quantile_tail_risk,
    granger_causality_test,
    significance_stars,
)
from src.models.ann_sentiment_dynamics import (
    SlidingWindowConfig,
    build_weekly_pattern_dataset,
    classify_weekly_motif,
    load_and_prepare_dataset,
    load_bank_group_returns,
    run_sliding_window_experiment,
)


def _fmt(v: Any, digits: int = 4, pct: bool = False) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, (bool, np.bool_)):
        return "Yes" if v else "No"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(fv):
        return "N/A"
    if pct:
        return f"{fv * 100:.2f}%"
    if digits == 0:
        return f"{int(round(fv))}"
    return f"{fv:.{digits}f}"


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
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
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        cells = []
        for col in headers:
            val = row[col]
            if col in float_cols:
                d, pct = float_cols[col]
                cells.append(_fmt(val, digits=d, pct=pct))
            elif isinstance(val, (bool, np.bool_)):
                cells.append("Yes" if val else "No")
            elif isinstance(val, (int, np.integer)):
                cells.append(str(int(val)))
            elif isinstance(val, (float, np.floating)):
                cells.append(_fmt(val, digits=4))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def generate_plots(
    out_dir: Path, exp: dict[str, Any], evals: dict[str, dict[str, Any]],
    motif_df: pd.DataFrame, econ: dict[str, Any], rolling_window: int = 60, source_label: str = "GEMINI",
) -> list[str]:
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
    dates = pd.to_datetime(exp["oos_dates"])
    targets = ["S_t", "avg_return", "log_volume"]
    target_titles = {
        "S_t": "Chỉ số cảm xúc S_t (T+1)",
        "avg_return": "Lợi suất ngành ngân hàng avg_return (T+1)",
        "log_volume": "Thanh khoản ngành ngân hàng log_volume (T+1, dự báo Δlog_vol)",
    }
    saved: list[str] = []

    # 1. OOS Forecast Trajectories
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for j, tname in enumerate(targets):
        ax = axes[j]
        ax.plot(dates, exp["y_true"][:, j], label="Thực tế (Actual)", color="#1f2937", lw=1.1, alpha=0.85)
        ax.plot(dates, exp["preds"]["ANN_Sliding_Full"][:, j], label="ANN v4 Regime-Gated Ensemble", color="#2563eb", lw=1.25, alpha=0.92)
        ax.plot(dates, exp["preds"]["Ridge_Multivariate"][:, j], label="Ridge Multivariate (Tuyến tính)", color="#d97706", lw=0.9, ls="--", alpha=0.7)
        ax.set_title(f"{target_titles[tname]} — Nguồn: {source_label}", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p1 = out_dir / "01_oos_forecast_trajectories.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.name)

    # 2. Benchmark Comparison
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    colors = ["#2563eb", "#60a5fa", "#f59e0b", "#10b981", "#9ca3af", "#6b7280"]
    for j, tname in enumerate(targets):
        mt = evals[tname]["metrics_table"]
        models, rmses, hits = mt["model"].tolist(), mt["rmse"].to_numpy(dtype=float), mt["hit_rate_delta"].to_numpy(dtype=float) * 100.0
        for ax, vals, title, fmt_s in [
            (axes[0, j], rmses, f"RMSE (Thấp hơn = Tốt hơn)\n{tname}", "{:.4f}"),
            (axes[1, j], hits, f"Directional Hit Rate Δy (%)\n{tname}", "{:.1f}%"),
        ]:
            bars = ax.bar(range(len(models)), vals, color=colors[:len(models)])
            if "Hit" in title:
                ax.axhline(50.0, color="#dc2626", ls="--", lw=1.0)
                ax.set_ylim(0, max(75.0, float(np.nanmax(vals)) + 8.0))
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=32, ha="right", fontsize=8)
            for b, v in zip(bars, vals):
                if math.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v, fmt_s.format(v), ha="center", va="bottom", fontsize=7.5)
    fig.suptitle(f"So sánh học thuật 6 mô hình Out-of-Sample — v4 ({source_label})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = out_dir / "02_model_benchmark_comparison.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2.name)

    # 3. Rolling Window Performance
    rw = max(15, min(rolling_window, len(dates) // 2))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for j, (tname, col) in enumerate([("S_t", "#2563eb"), ("avg_return", "#059669"), ("log_volume", "#d97706")]):
        yt, ypr = pd.Series(exp["y_true"][:, j], index=dates), pd.Series(exp["y_prev"][:, j], index=dates)
        ya, yar = pd.Series(exp["preds"]["ANN_Sliding_Full"][:, j], index=dates), pd.Series(exp["preds"]["AR_Lag5"][:, j], index=dates)
        axes[0].plot(dates, np.sqrt(((yt - ya) ** 2).rolling(rw).mean()) / (np.sqrt(((yt - yar) ** 2).rolling(rw).mean()) + 1e-12), label=f"{tname} (ANN v4 / AR5)", color=col, lw=1.3)
        axes[1].plot(dates, (((yt - ypr) > 0) == ((ya - ypr) > 0)).astype(float).rolling(rw).mean() * 100.0, label=f"{tname} ANN v4 Hit%", color=col, lw=1.3)
    axes[0].axhline(1.0, color="#dc2626", ls="--", lw=1.0, label="Ngưỡng hòa (1.0)")
    axes[0].set_title(f"Tỷ số RMSE trượt {rw} phiên (ANN v4 / AR5 — dưới 1.0 là ANN vượt trội)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[1].axhline(50.0, color="#dc2626", ls="--", lw=1.0, label="Ngẫu nhiên 50%")
    axes[1].set_title(f"Tỷ lệ dự báo đúng chiều trượt {rw} phiên của ANN v4 (%)", fontsize=10.5, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p3 = out_dir / "03_rolling_window_performance.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3.name)

    # 4. Weekly Motif Reactions
    if not motif_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
        x, labels, w = np.arange(len(motif_df)), motif_df["motif"].tolist(), 0.36
        for ax, (ca, cp, title) in zip(axes, [
            ("actual_next_S_t", "pred_next_S_t", "Cảm xúc ngày tiếp theo S_{t+1}"),
            ("actual_next_ret_bps", "pred_next_ret_bps", "Lợi suất ngân hàng T+1 (bps)"),
            ("actual_next_dliq", "pred_next_dliq", "Biến động thanh khoản Δlog_vol T+1"),
        ]):
            ax.bar(x - w / 2, motif_df[ca], width=w, label="Thực tế", color="#1f2937")
            ax.bar(x + w / 2, motif_df[cp], width=w, label="ANN v4 dự báo", color="#2563eb")
            ax.axhline(0.0, color="#6b7280", lw=0.8)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
            ax.legend(fontsize=8)
        fig.suptitle(f"Phản ứng ngày T+1 theo từng mẫu hình cảm xúc 1 tuần — v4 ({source_label})", fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p4 = out_dir / "04_sentiment_motif_reactions.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4.name)

    # 5. ANN Reaction Sensitivity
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
    ax.set_xticklabels(["∂S_{t+1}/∂x", "∂Return_{t+1}/∂x", "∂ΔLogVol_{t+1}/∂x"], fontsize=9.5, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=8, color="#111827")
    fig.colorbar(im, ax=ax, shrink=0.85, label="Độ nhạy có dấu (Mean Signed Gradient)")
    ax.set_title(f"Ma trận độ nhạy phản ứng ANN v4 — Top 12 đặc trưng ({source_label})", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p5 = out_dir / "05_ann_reaction_sensitivity.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5.name)

    # 6. 1-Step Net-of-Cost vs 2-Step Predict-then-Trade Equity Curve
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.0]})
    ax = axes[0]
    m1, mt, m2, mb = econ["one_step_netofcost"], econ["one_step_tail_guarded"], econ["two_step_raw"], econ["buy_and_hold"]
    ax.plot(dates, econ["equity_1step"], label=f"ANN v4 1-Step Net-of-Cost (Net Sharpe={m1['sharpe']:.2f}, TO={m1['avg_daily_turnover']:.3f})", color="#2563eb", lw=1.9)
    ax.plot(dates, econ["equity_1step_tail"], label=f"ANN v4 1-Step + CQR Tail Guard (Net Sharpe={mt['sharpe']:.2f}, MaxDD={mt['max_drawdown']:.1%})", color="#059669", lw=1.5)
    ax.plot(dates, econ["equity_buy_and_hold"], label=f"Buy & Hold Ngân hàng (Sharpe={mb['sharpe']:.2f}, MaxDD={mb['max_drawdown']:.1%})", color="#6b7280", lw=1.25, ls="--")
    ax.plot(dates, econ["equity_2step"], label=f"ANN 2-Step Predict-then-Trade (Net Sharpe={m2['sharpe']:.2f}, Gross={m2['gross_sharpe']:.2f})", color="#dc2626", lw=1.0, alpha=0.7, ls=":")
    ax.axhline(1.0, color="#9ca3af", lw=0.8)
    ax.set_title(f"Đối chiếu 1-Step Net-of-Cost ANN vs 2-Step (Net phí 15 bps/chiều) — {source_label}", fontsize=11, fontweight="bold")
    ax.set_ylabel("Giá trị danh mục (= 1.0)")
    ax.legend(loc="upper left", fontsize=8.2)

    axes[1].fill_between(dates, 0, econ["positions_1step"], color="#2563eb", alpha=0.22, label="Tỷ trọng 1-Step Net-of-Cost w_t")
    axes[1].plot(dates, econ["positions_1step_tail"], color="#059669", lw=1.1, label="Tỷ trọng 1-Step + CQR Tail Guard")
    axes[1].set_ylabel("Tỷ trọng w_t")
    axes[1].set_ylim(-0.05, 1.12)
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].set_title("Tỷ trọng danh mục liên tục w_t học trực tiếp từ hàm loss trừ phí 15 bps (AFA/JoF 2025)", fontsize=9.5)
    fig.tight_layout()
    p6 = out_dir / "06_economic_backtest_equity.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6.name)

    # 7. CQR Conformalized Quantile Tail-Risk & VaR 10%
    yt_ret = exp["y_true"][:, 1] * 100.0
    q10, q50, q90 = exp["q_preds_ann"][:, 0] * 100.0, exp["q_preds_ann"][:, 1] * 100.0, exp["q_preds_ann"][:, 2] * 100.0
    breach = yt_ret < q10
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.fill_between(dates, q10, q90, color="#93c5fd", alpha=0.35, label="Khoảng dự báo 80% ANN-CQR [q10, q90]")
    ax.plot(dates, yt_ret, color="#1f2937", lw=0.95, alpha=0.85, label="Lợi suất thực tế (%)")
    ax.plot(dates, q10, color="#dc2626", lw=1.15, ls="--", label="Ngưỡng VaR 10% ANN-CQR (q10)")
    ax.plot(dates, q50, color="#2563eb", lw=0.9, alpha=0.8, label="Trung vị dự báo (q50)")
    ax.scatter(dates[breach], yt_ret[breach], color="#dc2626", s=22, zorder=5, label=f"Vi phạm VaR 10% ({int(np.sum(breach))}/{len(yt_ret)} phiên = {np.mean(breach):.1%})")
    ax.axhline(0.0, color="#6b7280", lw=0.7)
    ax.set_ylabel("Lợi suất ngày (%)")
    ax.set_title(f"Dự báo Phân vị Hiệu chỉnh CQR & Rủi ro Đuôi VaR 10% — {source_label}", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.3, ncol=2)
    fig.tight_layout()
    p7 = out_dir / "07_quantile_tail_risk_var.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7.name)

    return saved


def _compute_structural_break_table(oos_df: pd.DataFrame, econ: dict[str, Any], break_date_str: str, tc_bps: float) -> pd.DataFrame:
    b_dt = pd.to_datetime(break_date_str)
    dates = oos_df["date"]
    if (dates < b_dt).sum() < 20 or (dates >= b_dt).sum() < 20:
        b_dt = dates.iloc[len(dates) // 2]
    rows = []
    for label, mask in [(f"Pre-Break (< {b_dt.date()})", (dates < b_dt).to_numpy()), (f"Post-Break (>= {b_dt.date()})", (dates >= b_dt).to_numpy())]:
        grp = oos_df.loc[mask]
        r_sub = grp["actual_avg_return"].to_numpy(dtype=float)
        m1, _ = _eval_position_series(r_sub, econ["positions_1step"][mask], tc_bps)
        mb, _ = _eval_position_series(r_sub, np.ones_like(r_sub), tc_bps)
        rows.append({
            "regime": label, "n_days": int(len(grp)),
            "rmse_S_t": float(np.sqrt(np.mean((grp["actual_S_t"] - grp["pred_ANN_S_t"]) ** 2))),
            "rmse_return": float(np.sqrt(np.mean((grp["actual_avg_return"] - grp["pred_ANN_avg_return"]) ** 2))),
            "hit_return_level": float(np.mean((grp["actual_avg_return"] >= 0) == (grp["pred_ANN_avg_return"] >= 0))),
            "rmse_log_vol": float(np.sqrt(np.mean((grp["actual_log_volume"] - grp["pred_ANN_log_volume"]) ** 2))),
            "net_sharpe_1step": m1["sharpe"], "net_sharpe_bh": mb["sharpe"],
        })
    return pd.DataFrame(rows)


def _compute_bank_dispersion_analysis(df_main: pd.DataFrame, group_df: pd.DataFrame | None, pattern_window: int = 5, flat_threshold: float = 0.02) -> dict[str, Any] | None:
    if group_df is None or group_df.empty:
        return None
    merged = pd.merge(df_main[["trade_date", "S_t"]], group_df, on="trade_date", how="inner").sort_values("trade_date").reset_index(drop=True)
    if len(merged) < 80:
        return None
    S = merged["S_t"].to_numpy(dtype=float)
    motifs = ["N/A"] * (pattern_window - 1) + [classify_weekly_motif(S[t - pattern_window + 1:t + 1], flat_threshold=flat_threshold) for t in range(pattern_window - 1, len(merged))]
    merged["motif_t"] = motifs
    merged["next_ret_state"], merged["next_ret_private"], merged["next_spread"] = merged["ret_state"].shift(-1), merged["ret_private"].shift(-1), merged["ret_spread"].shift(-1)
    valid = merged.iloc[pattern_window - 1:-1].dropna(subset=["next_ret_state", "next_ret_private"])
    rows = []
    for motif, grp in valid.groupby("motif_t"):
        if len(grp) < 5:
            continue
        sp = grp["next_spread"].to_numpy(dtype=float)
        t_stat, p_val = stats.ttest_1samp(sp, 0.0) if len(sp) >= 5 else (float("nan"), float("nan"))
        rows.append({
            "motif": motif, "count": int(len(grp)),
            "state_next_ret_bps": float(grp["next_ret_state"].mean() * 10000.0),
            "private_next_ret_bps": float(grp["next_ret_private"].mean() * 10000.0),
            "spread_priv_minus_state_bps": float(np.mean(sp) * 10000.0),
            "spread_tstat": float(t_stat), "spread_pvalue": float(p_val), "sig": significance_stars(float(p_val)),
        })
    return {
        "n_overlap_days": int(len(valid)),
        "date_range": f"{valid['trade_date'].min().date()} -> {valid['trade_date'].max().date()}",
        "motif_dispersion_table": pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True),
        "granger_S_to_state": granger_causality_test(merged["S_t"].to_numpy(), merged["ret_state"].to_numpy(), max_lag=5),
        "granger_S_to_private": granger_causality_test(merged["S_t"].to_numpy(), merged["ret_private"].to_numpy(), max_lag=5),
    }


def run_for_source(source_name: str, cfg_raw: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg, pat_cfg, sw_cfg, ann_cfg, eval_cfg = (
        cfg_raw.get("data", {}), cfg_raw.get("pattern_observation", {}),
        cfg_raw.get("sliding_window", {}), cfg_raw.get("ann_model", {}), cfg_raw.get("academic_evaluation", {}),
    )
    df, meta = load_and_prepare_dataset(REPO_ROOT, input_path=args.input, sentiment_source=source_name, candidate_paths=data_cfg.get("candidate_paths"))
    pattern_window = args.pattern_window or int(pat_cfg.get("window_days", 5))
    flat_threshold = float(pat_cfg.get("flat_threshold", 0.02))
    include_range = bool(pat_cfg.get("include_range", True))
    regime_window = int(pat_cfg.get("regime_window", 20))

    adf_df = pd.DataFrame([{"series": col, **adf_stationarity_test(df[col].to_numpy(dtype=float), max_lags=5)} for col in ("S_t", "avg_return", "log_volume")])
    granger_max_lag = int(eval_cfg.get("granger_max_lag", 5))
    granger_df = pd.DataFrame([
        {
            "direction": f"{c} -> {e}", "best_lag": g["best_lag"],
            "f_stat": g["best_f"], "p_value": g["best_p"], "sig": significance_stars(g["best_p"]),
        }
        for c, e in [("S_t", "avg_return"), ("S_t", "log_volume"), ("avg_return", "S_t"), ("log_volume", "S_t"), ("log_volume", "avg_return"), ("avg_return", "log_volume")]
        for g in [granger_causality_test(df[c].to_numpy(dtype=float), df[e].to_numpy(dtype=float), max_lag=granger_max_lag)]
    ])

    dataset = build_weekly_pattern_dataset(df, pattern_window=pattern_window, flat_threshold=flat_threshold, include_range=include_range, regime_window=regime_window)
    epochs = args.epochs or int(ann_cfg.get("epochs", 90))
    warm_epochs = int(ann_cfg.get("warm_start_epochs", 35))
    n_ensemble = args.n_ensemble or int(ann_cfg.get("n_ensemble", 3))
    mcs_reps = int(eval_cfg.get("mcs_bootstrap_reps", 800))
    if args.quick:
        epochs, warm_epochs, n_ensemble, mcs_reps = min(epochs, 25), min(warm_epochs, 12), 1, 200

    s_cfg = SlidingWindowConfig(
        window_mode=args.window_mode or str(sw_cfg.get("window_mode", "sliding")),
        train_window=args.train_window or int(sw_cfg.get("train_window", 500)),
        val_ratio=float(sw_cfg.get("val_ratio", 0.15)),
        step_size=args.step_size or int(sw_cfg.get("step_size", 15)),
        test_size=args.test_size or int(sw_cfg.get("test_size", 400)),
        recency_half_life=float(sw_cfg.get("recency_half_life", 180.0)),
        warm_start=bool(sw_cfg.get("warm_start", True)),
        backend=args.backend or str(ann_cfg.get("backend", "auto")),
        pattern_latent_dim=int(ann_cfg.get("pattern_latent_dim", 8)),
        market_latent_dim=int(ann_cfg.get("market_latent_dim", 12)),
        hidden_dims=list(ann_cfg.get("hidden_dims", [24, 12])),
        dropout=float(ann_cfg.get("dropout", 0.30)),
        learning_rate=float(ann_cfg.get("learning_rate", 1.5e-3)),
        weight_decay=float(ann_cfg.get("weight_decay", 5e-3)),
        loss_type=str(ann_cfg.get("loss_type", "huber")),
        huber_delta=float(ann_cfg.get("huber_delta", 1.0)),
        n_ensemble=n_ensemble,
        predict_liquidity_delta=bool(ann_cfg.get("predict_liquidity_delta", True)),
        val_shrinkage_calibration=bool(ann_cfg.get("val_shrinkage_calibration", True)),
        quantiles=list(ann_cfg.get("quantiles", [0.10, 0.50, 0.90])),
        quantile_loss_weight=float(ann_cfg.get("quantile_loss_weight", 0.65)),
        conformal_cqr=bool(ann_cfg.get("conformal_cqr", True)),
        portfolio_loss_weight=float(ann_cfg.get("portfolio_loss_weight", 0.35)),
        portfolio_tc_bps=float(ann_cfg.get("portfolio_tc_bps", 15.0)),
        portfolio_turnover_penalty=float(ann_cfg.get("portfolio_turnover_penalty", 2.5)),
        epochs=epochs, warm_start_epochs=warm_epochs,
        batch_size=int(ann_cfg.get("batch_size", 32)),
        early_stopping_patience=int(ann_cfg.get("early_stopping_patience", 14)),
        grad_clip_norm=float(ann_cfg.get("grad_clip_norm", 1.0)),
        loss_weights=list(ann_cfg.get("loss_weights", [1.0, 1.8, 1.0])),
        seed=int(ann_cfg.get("seed", 42)),
    )
    exp = run_sliding_window_experiment(dataset, s_cfg, verbose=True)

    dm_h = int(eval_cfg.get("dm_horizon", 1))
    lb_lags = list(eval_cfg.get("ljung_box_lags", [5, 10]))
    mcs_blk = int(eval_cfg.get("mcs_block_len", 5))
    evals = {
        tname: evaluate_model_suite(
            y_true=exp["y_true"][:, j], preds_by_model={m: arr[:, j] for m, arr in exp["preds"].items()},
            y_prev=exp["y_prev"][:, j], y_train_mean=exp["train_means"][:, j],
            primary_model="ANN_Sliding_Full", dm_horizon=dm_h, ljung_box_lags=lb_lags,
            mcs_reps=mcs_reps, mcs_block_len=mcs_blk,
        )
        for j, tname in enumerate(dataset.target_names)
    }

    q_eval = evaluate_quantile_tail_risk(exp["y_true"][:, 1], exp["q_preds_ann"], exp["q_preds_emp"], quantiles=s_cfg.quantiles)

    oos_df = pd.DataFrame({
        "date": pd.to_datetime(exp["oos_dates"]), "obs_date": pd.to_datetime(exp["oos_obs_dates"]), "motif": exp["oos_motifs"],
        "actual_S_t": exp["y_true"][:, 0], "prev_S_t": exp["y_prev"][:, 0], "pred_ANN_S_t": exp["preds"]["ANN_Sliding_Full"][:, 0],
        "actual_avg_return": exp["y_true"][:, 1], "prev_avg_return": exp["y_prev"][:, 1], "pred_ANN_avg_return": exp["preds"]["ANN_Sliding_Full"][:, 1],
        "pred_ANN_ret_q10_cqr": exp["q_preds_ann"][:, 0], "pred_ANN_ret_q50": exp["q_preds_ann"][:, 1], "pred_ANN_ret_q90_cqr": exp["q_preds_ann"][:, 2],
        "pred_ANN_1step_weight": exp["direct_weights_oos"],
        "actual_log_volume": exp["y_true"][:, 2], "prev_log_volume": exp["y_prev"][:, 2], "pred_ANN_log_volume": exp["preds"]["ANN_Sliding_Full"][:, 2],
    })
    motif_df = pd.DataFrame([
        {
            "motif": motif, "count": int(len(grp)), "share": len(grp) / len(oos_df),
            "actual_next_S_t": float(grp["actual_S_t"].mean()), "pred_next_S_t": float(grp["pred_ANN_S_t"].mean()),
            "actual_next_ret_bps": float(grp["actual_avg_return"].mean() * 10000.0), "pred_next_ret_bps": float(grp["pred_ANN_avg_return"].mean() * 10000.0),
            "actual_next_dliq": float((grp["actual_log_volume"] - grp["prev_log_volume"]).mean()),
            "pred_next_dliq": float((grp["pred_ANN_log_volume"] - grp["prev_log_volume"]).mean()),
            "ret_hit_rate": float(np.mean((grp["actual_avg_return"] >= 0) == (grp["pred_ANN_avg_return"] >= 0))),
        }
        for motif, grp in oos_df.groupby("motif")
    ]).sort_values("count", ascending=False).reset_index(drop=True)

    oos_df["year"] = oos_df["date"].dt.year
    yearly_df = pd.DataFrame([
        {
            "year": int(yr), "n_days": int(len(grp)),
            "rmse_S_t": float(np.sqrt(np.mean((grp["actual_S_t"] - grp["pred_ANN_S_t"]) ** 2))),
            "hit_dS_t": float(np.mean(((grp["actual_S_t"] - grp["prev_S_t"]) > 0) == ((grp["pred_ANN_S_t"] - grp["prev_S_t"]) > 0))),
            "rmse_return": float(np.sqrt(np.mean((grp["actual_avg_return"] - grp["pred_ANN_avg_return"]) ** 2))),
            "hit_return": float(np.mean((grp["actual_avg_return"] >= 0) == (grp["pred_ANN_avg_return"] >= 0))),
            "rmse_log_vol": float(np.sqrt(np.mean((grp["actual_log_volume"] - grp["pred_ANN_log_volume"]) ** 2))),
        }
        for yr, grp in oos_df.groupby("year")
    ])

    tc_bps = float(eval_cfg.get("transaction_cost_bps", 15.0))
    dsr_trials = int(eval_cfg.get("dsr_n_trials", 4))
    econ = compute_economic_backtest(
        actual_returns=exp["y_true"][:, 1], pred_returns=exp["preds"]["ANN_Sliding_Full"][:, 1],
        direct_weights=exp["direct_weights_oos"], transaction_cost_bps=tc_bps,
        q10_preds=exp["q_preds_ann"][:, 0], portfolio_cfg=eval_cfg.get("portfolio"),
        tc_grid_bps=eval_cfg.get("tc_sensitivity_grid_bps"), dsr_n_trials=dsr_trials,
    )
    econ_table = pd.DataFrame([
        {"strategy": "ANN v4 1-Step Net-of-Cost (AFA/JoF)", **econ["one_step_netofcost"]},
        {"strategy": "ANN v4 1-Step + CQR Tail Guard", **econ["one_step_tail_guarded"]},
        {"strategy": "ANN 2-Step Predict-then-Trade", **econ["two_step_raw"]},
        {"strategy": "Buy & Hold Ngân hàng", **econ["buy_and_hold"]},
    ])

    break_df = _compute_structural_break_table(oos_df, econ, str(eval_cfg.get("structural_break_date", "2025-04-01")), tc_bps)
    group_df = load_bank_group_returns(REPO_ROOT, state_banks=data_cfg.get("state_owned_banks"), candidate_files=data_cfg.get("ticker_price_candidates"))
    dispersion = _compute_bank_dispersion_analysis(df, group_df, pattern_window=pattern_window, flat_threshold=flat_threshold)

    # Save CSVs
    oos_df.to_csv(out_dir / "oos_predictions.csv", index=False, encoding="utf-8-sig")
    exp["window_logs"].to_csv(out_dir / "sliding_window_logs.csv", index=False, encoding="utf-8-sig")
    exp["sensitivity"].to_csv(out_dir / "ann_reaction_sensitivity.csv", index=False, encoding="utf-8-sig")
    motif_df.to_csv(out_dir / "weekly_motif_reactions.csv", index=False, encoding="utf-8-sig")
    yearly_df.to_csv(out_dir / "yearly_oos_stability.csv", index=False, encoding="utf-8-sig")
    break_df.to_csv(out_dir / "structural_break_robustness.csv", index=False, encoding="utf-8-sig")
    adf_df.to_csv(out_dir / "adf_stationarity.csv", index=False, encoding="utf-8-sig")
    granger_df.to_csv(out_dir / "granger_causality.csv", index=False, encoding="utf-8-sig")
    econ_table.to_csv(out_dir / "economic_backtest.csv", index=False, encoding="utf-8-sig")
    econ["tc_sensitivity_table"].to_csv(out_dir / "tc_sensitivity.csv", index=False, encoding="utf-8-sig")
    q_eval["summary_table"].to_csv(out_dir / "quantile_tail_risk_tests.csv", index=False, encoding="utf-8-sig")
    if dispersion is not None:
        dispersion["motif_dispersion_table"].to_csv(out_dir / "bank_group_dispersion.csv", index=False, encoding="utf-8-sig")
    for tname, ev in evals.items():
        ev["metrics_table"].to_csv(out_dir / f"metrics_{tname}.csv", index=False, encoding="utf-8-sig")
        ev["pairwise_tests"].to_csv(out_dir / f"pairwise_tests_{tname}.csv", index=False, encoding="utf-8-sig")
        ev["mcs_table"].to_csv(out_dir / f"mcs_{tname}.csv", index=False, encoding="utf-8-sig")

    plots = generate_plots(out_dir, exp, evals, motif_df, econ, int(eval_cfg.get("rolling_eval_window", 60)), source_name.upper())

    sens_top = exp["sensitivity"].copy()
    sens_top["total_abs_grad"] = sens_top["abs_grad_S_t"] + sens_top["abs_grad_avg_return"] + sens_top["abs_grad_log_volume"]
    sens_top = sens_top.sort_values("total_abs_grad", ascending=False).head(15)
    lf = exp["live_forecast"]

    md_lines = [
        f"# Báo cáo Kiểm định Học thuật — ANN Sliding-Window Sentiment Dynamics v4 ({source_name.upper()})",
        "",
        f"- **Thời điểm chạy:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Tệp dữ liệu nguồn:** `{meta['source_file']}` (`N = {meta['n_rows']}` phiên, `{meta['date_start']}` → `{meta['date_end']}`)",
        f"- **Cơ chế trượt thời gian:** `{s_cfg.window_mode}` | `train_window = {s_cfg.train_window}` | `step_size = {s_cfg.step_size}` | `OOS = {len(oos_df)}` phiên (`{oos_df['date'].min().date()}` → `{oos_df['date'].max().date()}`)",
        f"- **Kiến trúc ANN v4 (`{exp['backend']}`):** Volatility-Regime Gated + Residual-AR + **1-Step Net-of-Cost Head (`tc={s_cfg.portfolio_tc_bps:.0f} bps`)** + **CQR Quantile VaR 10%** (`n_ensemble={s_cfg.n_ensemble}`, `conformal_cqr={s_cfg.conformal_cqr}`)",
        "",
        "## 1. Dự báo sống cho ngày giao dịch kế tiếp (T+1)",
        "",
        f"- **Ngày quan sát gần nhất (`T`):** `{lf['last_observed_date']}` | **Mẫu hình 1 tuần:** `{lf['observed_weekly_motif']}`",
        f"- **Dự báo `S_{{T+1}}`:** `{lf['pred_next_S_t']:+.4f}` | **Thanh khoản `log_volume_{{T+1}}`:** `{lf['pred_next_log_volume']:.4f}`",
        f"- **Dự báo lợi suất `avg_return_{{T+1}}`:** `{lf['pred_next_avg_return']*100:+.4f}%` | **Khoảng CQR 80% `[q10, q50, q90]`:** `[{lf['pred_next_return_q10']*100:+.2f}%, {lf['pred_next_return_q50']*100:+.2f}%, {lf['pred_next_return_q90']*100:+.2f}%]`",
        f"- **Tỷ trọng tối ưu 1-Step Net-of-Cost `w_{{T+1}}`:** `{lf['pred_next_1step_weight']*100:.1f}%`",
        "",
        "## 2. Chẩn đoán kinh tế lượng chuỗi gốc (ADF & Granger Causality)",
        "",
        _df_to_md(adf_df, {"adf_stat": (4, False), "best_lag": (0, False)}),
        "",
        _df_to_md(granger_df, {"best_lag": (0, False), "f_stat": (4, False), "p_value": (4, False)}),
        "",
    ]

    sec_num = 3
    for tname, label_vi in [("S_t", "Chỉ số cảm xúc S_t (T+1)"), ("avg_return", "Lợi suất ngành ngân hàng avg_return (T+1)"), ("log_volume", "Thanh khoản ngành ngân hàng log_volume (T+1)")]:
        mt, pw, mcs = evals[tname]["metrics_table"], evals[tname]["pairwise_tests"], evals[tname]["mcs_table"]
        md_lines += [
            f"## {sec_num}. Kiểm định học thuật — Biến mục tiêu: {label_vi}",
            "",
            f"### {sec_num}.1. Độ chính xác điểm (Point Forecast Accuracy)", "",
            _df_to_md(mt[["model", "n", "rmse", "mae", "r2_oos", "theil_u1", "theil_u2", "pearson_r", "spearman_rho"]], {"n": (0, False), "rmse": (5, False), "mae": (5, False), "r2_oos": (4, False), "theil_u1": (4, False), "theil_u2": (4, False), "pearson_r": (4, False), "spearman_rho": (4, False)}),
            "",
            f"### {sec_num}.2. Độ chính xác xu hướng & Kiểm định định thời (PT 1992 & HM 1981)", "",
            _df_to_md(mt[["model", "hit_rate_level", "hit_rate_delta", "f1_macro_dir", "pt_stat", "pt_pvalue", "hm_skill", "hm_pvalue"]], {"hit_rate_level": (2, True), "hit_rate_delta": (2, True), "f1_macro_dir": (4, False), "pt_stat": (3, False), "pt_pvalue": (4, False), "hm_skill": (4, False), "hm_pvalue": (4, False)}),
            "",
            f"### {sec_num}.3. So sánh cặp mô hình (Diebold–Mariano HLN & Clark–West)", "",
            _df_to_md(pw, {"dm_mse_stat": (3, False), "dm_mse_pvalue": (4, False), "dm_mae_stat": (3, False), "dm_mae_pvalue": (4, False), "cw_stat": (3, False), "cw_pvalue": (4, False)}),
            "",
            f"### {sec_num}.4. Model Confidence Set (MCS — Hansen, Lunde & Nason, 2011)", "",
            _df_to_md(mcs, {"mean_loss": (6, False), "mcs_pvalue": (4, False)}),
            "",
            f"### {sec_num}.5. Chẩn đoán phần dư (Mincer–Zarnowitz, Ljung–Box, Jarque–Bera)", "",
            _df_to_md(mt[["model", "mz_alpha", "mz_beta", "mz_pvalue", f"lb_p_lag{lb_lags[0]}", f"lb_p_lag{lb_lags[-1]}", "jb_pvalue", "skewness", "excess_kurtosis"]], {"mz_alpha": (4, False), "mz_beta": (4, False), "mz_pvalue": (4, False), f"lb_p_lag{lb_lags[0]}": (4, False), f"lb_p_lag{lb_lags[-1]}": (4, False), "jb_pvalue": (4, False), "skewness": (3, False), "excess_kurtosis": (3, False)}),
            "",
        ]
        sec_num += 1

    md_lines += [
        f"## {sec_num}. Kiểm định Dự báo Phân vị Hiệu chỉnh CQR & VaR 10% (Kupiec 1995 & Christoffersen 1998)", "",
        _df_to_md(q_eval["summary_table"], {"pinball_q10": (5, False), "pinball_q50": (5, False), "pinball_q90": (5, False), "mean_pinball": (5, False), "pi80_coverage": (2, True), "winkler_score_80": (5, False), "breach_count": (0, False), "breach_rate": (2, True), "kupiec_lr": (3, False), "kupiec_p": (4, False), "christoffersen_ind_p": (4, False), "christoffersen_cc_p": (4, False)}),
        "",
        f"## {sec_num + 1}. Phân tích mẫu hình cảm xúc 1 tuần (Weekly Motif Reactions — OOS)", "",
        _df_to_md(motif_df, {"count": (0, False), "share": (2, True), "actual_next_S_t": (4, False), "pred_next_S_t": (4, False), "actual_next_ret_bps": (2, False), "pred_next_ret_bps": (2, False), "actual_next_dliq": (4, False), "pred_next_dliq": (4, False), "ret_hit_rate": (2, True)}),
        "",
        f"## {sec_num + 2}. Ma trận độ nhạy phản ứng ANN v4 (Top 15 đặc trưng theo |∂ŷ/∂x|)", "",
        _df_to_md(sens_top[["feature", "group", "signed_grad_S_t", "signed_grad_avg_return", "signed_grad_log_volume", "total_abs_grad"]], {"signed_grad_S_t": (4, False), "signed_grad_avg_return": (4, False), "signed_grad_log_volume": (4, False), "total_abs_grad": (4, False)}),
        "",
        f"## {sec_num + 3}. Đánh giá Giá trị Kinh tế v4: 1-Step Net-of-Cost vs 2-Step & Deflated Sharpe Ratio (Phí {tc_bps:.1f} bps/chiều)", "",
        _df_to_md(econ_table, {"cum_return": (2, True), "ann_return": (2, True), "ann_vol": (2, True), "gross_sharpe": (3, False), "sharpe": (3, False), "dsr_prob": (3, False), "sortino": (3, False), "max_drawdown": (2, True), "calmar": (3, False), "win_rate": (2, True), "profit_factor": (3, False), "avg_daily_turnover": (4, False), "ann_fee_drag": (2, True)}),
        "",
        f"### {sec_num + 3}.1. Độ nhạy theo chi phí giao dịch (Limits to Arbitrage: 0 → 25 bps/chiều)", "",
        _df_to_md(econ["tc_sensitivity_table"], {"tc_bps_per_side": (1, False), "sharpe_1step_netofcost": (3, False), "sharpe_1step_tailguard": (3, False), "sharpe_2step_raw": (3, False), "sharpe_buy_and_hold": (3, False), "ann_ret_1step": (2, True)}),
        "",
        f"## {sec_num + 4}. Kiểm định Đứt gãy Cấu trúc (Pre/Post Shock) & Độ ổn định từng năm", "",
        _df_to_md(break_df, {"n_days": (0, False), "rmse_S_t": (4, False), "rmse_return": (5, False), "hit_return_level": (2, True), "rmse_log_vol": (4, False), "net_sharpe_1step": (3, False), "net_sharpe_bh": (3, False)}),
        "",
        _df_to_md(yearly_df, {"year": (0, False), "n_days": (0, False), "rmse_S_t": (4, False), "hit_dS_t": (2, True), "rmse_return": (5, False), "hit_return": (2, True), "rmse_log_vol": (4, False)}),
        "",
    ]

    next_sec = sec_num + 5
    if dispersion is not None:
        gs, gp = dispersion["granger_S_to_state"], dispersion["granger_S_to_private"]
        md_lines += [
            f"## {next_sec}. Phân hóa Hành vi: Ngân hàng Quốc doanh (Big 4) vs TMCP Tư nhân", "",
            f"- **Giai đoạn khớp dữ liệu:** `{dispersion['date_range']}` (`N = {dispersion['n_overlap_days']}` phiên)",
            f"- **Granger `S_t → Quốc doanh`:** lag `{gs['best_lag']}`, F = `{_fmt(gs['best_f'], 3)}`, p = `{_fmt(gs['best_p'], 4)}` `{significance_stars(gs['best_p'])}`",
            f"- **Granger `S_t → TMCP Tư nhân`:** lag `{gp['best_lag']}`, F = `{_fmt(gp['best_f'], 3)}`, p = `{_fmt(gp['best_p'], 4)}` `{significance_stars(gp['best_p'])}`", "",
            _df_to_md(dispersion["motif_dispersion_table"], {"count": (0, False), "state_next_ret_bps": (2, False), "private_next_ret_bps": (2, False), "spread_priv_minus_state_bps": (2, False), "spread_tstat": (3, False), "spread_pvalue": (4, False)}), "",
        ]
        next_sec += 1

    md_lines += [f"## {next_sec}. Danh sách 7 biểu đồ trực quan đã xuất", ""] + [f"- `{p}`" for p in plots]
    md_path = out_dir / "ann_academic_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    report_json = {
        "version": "v4", "meta": meta, "live_forecast": lf,
        "adf_stationarity": adf_df.to_dict(orient="records"),
        "granger_causality": granger_df.to_dict(orient="records"),
        "targets": {t: {"metrics": ev["metrics_table"].to_dict(orient="records"), "pairwise_tests": ev["pairwise_tests"].to_dict(orient="records"), "mcs": ev["mcs_table"].to_dict(orient="records")} for t, ev in evals.items()},
        "quantile_tail_risk": q_eval["summary_table"].to_dict(orient="records"),
        "motif_reactions": motif_df.to_dict(orient="records"),
        "economic_backtest": {
            "transaction_cost_bps": tc_bps,
            "one_step_netofcost": econ["one_step_netofcost"],
            "one_step_tail_guarded": econ["one_step_tail_guarded"],
            "two_step_raw": econ["two_step_raw"],
            "buy_and_hold": econ["buy_and_hold"],
            "tc_sensitivity": econ["tc_sensitivity_table"].to_dict(orient="records"),
        },
        "structural_break": break_df.to_dict(orient="records"),
        "yearly_stability": yearly_df.to_dict(orient="records"),
        "plots": plots,
    }
    (out_dir / "ann_academic_report.json").write_text(json.dumps(_clean_json(report_json), ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"HOÀN TẤT KIỂM ĐỊNH HỌC THUẬT ANN SLIDING-WINDOW v4 ({source_name.upper()})")
    print("=" * 78)
    for tname in ("S_t", "avg_return", "log_volume"):
        mt, mcs = evals[tname]["metrics_table"], evals[tname]["mcs_table"]
        ra, rm = mt[mt["model"] == "ANN_Sliding_Full"].iloc[0], mcs[mcs["model"] == "ANN_Sliding_Full"].iloc[0]
        print(f"  [{tname:10s}] RMSE={ra['rmse']:.5f} | R2_OOS={ra['r2_oos']:+.4f} | Hit(lvl/Δ)={ra['hit_rate_level']:.1%}/{ra['hit_rate_delta']:.1%} | MCS p={rm['mcs_pvalue']:.3f}")
    qt = q_eval["summary_table"].iloc[0]
    print(f"  [CQR VaR10%] Breach={qt['breach_rate']:.1%} | Kupiec p={qt['kupiec_p']:.3f} | Christoffersen CC p={qt['christoffersen_cc_p']:.3f} | 80%PI={qt['pi80_coverage']:.1%}")
    m1, m2, bh = econ["one_step_netofcost"], econ["two_step_raw"], econ["buy_and_hold"]
    print(f"  [1-Step ANN] Net Sharpe={m1['sharpe']:.3f} (Gross={m1['gross_sharpe']:.3f}, DSR={m1['dsr_prob']:.3f}, TO={m1['avg_daily_turnover']:.3f}, Fee={m1['ann_fee_drag']:.1%})")
    print(f"  [2-Step ANN] Net Sharpe={m2['sharpe']:.3f} (Gross={m2['gross_sharpe']:.3f}, TO={m2['avg_daily_turnover']:.3f}) | B&H Sharpe={bh['sharpe']:.3f}")
    print(f"  [Báo cáo   ] {md_path}")
    return report_json


def main() -> int:
    ap = argparse.ArgumentParser(description="FSE Module 10 (v4): 1-Step Net-of-Cost + Regime-Gated + CQR ANN")
    ap.add_argument("--config", default="config/ann_dynamics.yaml")
    ap.add_argument("--input", default=None)
    ap.add_argument("--sentiment-source", choices=["gemini", "model", "both"], default=None)
    ap.add_argument("--pattern-window", type=int, default=None)
    ap.add_argument("--train-window", type=int, default=None)
    ap.add_argument("--step-size", type=int, default=None)
    ap.add_argument("--test-size", type=int, default=None)
    ap.add_argument("--window-mode", choices=["sliding", "expanding"], default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n-ensemble", type=int, default=None)
    ap.add_argument("--backend", choices=["auto", "torch", "numpy"], default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    src_opt = args.sentiment_source or cfg_raw.get("data", {}).get("sentiment_source", "gemini")
    base_out = Path(args.outdir) if args.outdir else (REPO_ROOT / cfg_raw.get("output", {}).get("base_dir", "data/processed/ann_dynamics"))
    for src in (["gemini", "model"] if src_opt == "both" else [src_opt]):
        run_for_source(src, cfg_raw, args, base_out / src if src_opt == "both" else base_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

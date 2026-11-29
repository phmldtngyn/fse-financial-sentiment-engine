# -*- coding: utf-8 -*-
"""
tests/test_ann_dynamics.py (v4)
===============================
Kiểm thử tự động cho Module ANN Sliding-Window v4:
- Zero-leakage, Regime-Gated features, CQR conformal offsets, DSR, MCS, Kupiec/Christoffersen,
  1-Step Net-of-Cost backtest và chạy CLI end-to-end (7 biểu đồ).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.ann_academic_metrics import (
    compute_economic_backtest,
    deflated_sharpe_ratio,
    evaluate_quantile_tail_risk,
    model_confidence_set,
)
from src.models.ann_sentiment_dynamics import (
    _fit_cqr_offsets,
    build_weekly_pattern_dataset,
    classify_weekly_motif,
)


def _make_synthetic_banking_df(n: int = 280, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    S, V, R = np.zeros(n), np.zeros(n), np.zeros(n)
    V[0] = 17.5
    for t in range(1, n):
        shift = 1.2 if t > n * 0.65 else 0.0
        S[t] = np.clip(0.55 * S[t - 1] + 4.0 * R[t - 1] + 0.05 * (V[t - 1] - (17.5 + shift)) + rng.normal(0, 0.18), -1.0, 1.0)
        V[t] = (17.5 + shift) + 0.65 * (V[t - 1] - (17.5 + shift)) + 0.25 * abs(S[t - 1]) + rng.normal(0, 0.22)
        dS = S[t - 1] - (S[t - 2] if t >= 2 else 0.0)
        R[t] = 0.0008 + 0.008 * S[t - 1] + 0.006 * dS * np.tanh(V[t - 1] - 17.5) + rng.normal(0, 0.012)
    G = np.abs(R) * 1.4 + rng.uniform(0.005, 0.015, size=n)
    return pd.DataFrame({
        "trade_date": dates, "S_t": S, "S_model": np.clip(S + rng.normal(0, 0.08, size=n), -1.0, 1.0),
        "n_news": rng.integers(5, 40, size=n), "avg_return": R, "log_volume": V, "avg_range": G,
    })


def test_v4_core_components() -> None:
    assert classify_weekly_motif(np.array([0.2, -0.1, -0.3, 0.0, 0.35])) == "V_Reversal_Up"

    df = _make_synthetic_banking_df(120)
    ds1 = build_weekly_pattern_dataset(df, pattern_window=5)
    assert len(ds1.regime_col_indices) >= 2
    df2 = df.copy()
    df2.loc[len(df2) - 1, ["S_t", "avg_return", "log_volume"]] = [0.99, 0.25, 25.0]
    ds2 = build_weekly_pattern_dataset(df2, pattern_window=5)
    assert np.allclose(ds1.X_sent, ds2.X_sent) and np.allclose(ds1.X_mkt, ds2.X_mkt)

    # CQR offset check
    rng = np.random.default_rng(11)
    y_val = rng.normal(0, 0.02, size=100)
    q_narrow = np.column_stack([np.full(100, -0.005), np.zeros(100), np.full(100, 0.005)])
    d_lo, d_hi = _fit_cqr_offsets(y_val, q_narrow, alpha_tail=0.10)
    assert d_lo > 0 and d_hi > 0, "CQR phải mở rộng khoảng dự báo hẹp để đạt coverage!"

    # DSR & 1-Step backtest
    r = rng.normal(0.001, 0.012, size=180)
    dsr = deflated_sharpe_ratio(r, n_trials=4)
    assert 0.0 <= dsr <= 1.0
    w_smooth = np.clip(0.75 + 0.1 * np.sin(np.linspace(0, 6, 180)), 0.0, 1.0)
    econ = compute_economic_backtest(r, r + rng.normal(0, 0.01, 180), direct_weights=w_smooth, transaction_cost_bps=15.0)
    assert np.isfinite(econ["one_step_netofcost"]["dsr_prob"])
    assert econ["one_step_netofcost"]["avg_daily_turnover"] < econ["two_step_raw"]["avg_daily_turnover"]

    # MCS & Quantile VaR
    mcs = model_confidence_set(r, {"Good": r * 0.9, "Bad": rng.normal(0, 0.05, 180)}, n_bootstrap=150)
    assert bool(mcs.loc[mcs["model"] == "Good", "in_mcs_95"].iloc[0]) is True
    qe = evaluate_quantile_tail_risk(r, np.column_stack([r - 0.015, r, r + 0.015]), np.tile(np.quantile(r, [0.1, 0.5, 0.9]), (180, 1)))
    assert len(qe["summary_table"]) == 2


def test_end_to_end_cli() -> None:
    df = _make_synthetic_banking_df(280)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = tmp_path / "synthetic_banking_sentiment.csv"
        out_dir = tmp_path / "out_report"
        df.to_csv(csv_path, index=False)

        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "10_ann_sentiment_dynamics.py"),
            "--input", str(csv_path), "--outdir", str(out_dir),
            "--train-window", "150", "--step-size", "25", "--test-size", "80", "--quick",
        ]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        assert res.returncode == 0, f"CLI thất bại:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert (out_dir / "ann_academic_report.md").exists()
        assert (out_dir / "ann_academic_report.json").exists()
        for plot_name in (
            "01_oos_forecast_trajectories.png", "02_model_benchmark_comparison.png",
            "03_rolling_window_performance.png", "04_sentiment_motif_reactions.png",
            "05_ann_reaction_sensitivity.png", "06_economic_backtest_equity.png",
            "07_quantile_tail_risk_var.png",
        ):
            assert (out_dir / plot_name).exists(), f"Thiếu biểu đồ {plot_name}"


if __name__ == "__main__":
    test_v4_core_components()
    test_end_to_end_cli()
    print("[OK] Tất cả các bài kiểm thử test_ann_dynamics.py (v4) đã vượt qua!")

# -*- coding: utf-8 -*-
"""
tests/test_ann_dynamics.py
==========================
Kiểm thử tự động cho Module ANN Sliding-Window:
1. Kiểm tra không rò rỉ tương lai (Zero Lookahead Leakage) trong tạo đặc trưng & CausalScaler.
2. Kiểm tra phân loại mẫu hình cảm xúc 1 tuần (Weekly Motif).
3. Kiểm tra toàn bộ hàm kiểm định học thuật (DM-HLN, Clark-West, PT, HM, MZ, Ljung-Box, JB, ADF, Granger, Backtest).
4. Kiểm tra chạy End-to-End pipeline trên dữ liệu tổng hợp có quy luật cảm xúc–thanh khoản–lợi suất.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.ann_academic_metrics import (
    adf_stationarity_test,
    clark_west_test,
    compute_directional_metrics,
    compute_economic_backtest,
    compute_point_metrics,
    diebold_mariano_hln_test,
    granger_causality_test,
    jarque_bera_diagnostics,
    ljung_box_test,
    mincer_zarnowitz_test,
)
from src.models.ann_sentiment_dynamics import (
    SlidingWindowConfig,
    build_weekly_pattern_dataset,
    classify_weekly_motif,
    run_sliding_window_experiment,
)


def _make_synthetic_banking_df(n: int = 320, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    S = np.zeros(n)
    V = np.zeros(n)
    R = np.zeros(n)
    V[0] = 17.5
    for t in range(1, n):
        # Cảm xúc có tính quán tính + phản ứng với lợi suất & cú sốc thanh khoản phiên trước
        S[t] = np.clip(0.55 * S[t - 1] + 4.0 * R[t - 1] + 0.10 * (V[t - 1] - 17.5) + rng.normal(0, 0.18), -1.0, 1.0)
        # Thanh khoản phản ứng với độ lớn cảm xúc |S_{t-1}|
        V[t] = 17.5 + 0.65 * (V[t - 1] - 17.5) + 0.25 * abs(S[t - 1]) + rng.normal(0, 0.22)
        # Lợi suất phản ứng phi tuyến với xu hướng cảm xúc & thanh khoản
        dS = S[t - 1] - (S[t - 2] if t >= 2 else 0.0)
        R[t] = 0.008 * S[t - 1] + 0.006 * dS * np.tanh(V[t - 1] - 17.5) + rng.normal(0, 0.012)
    G = np.abs(R) * 1.4 + rng.uniform(0.005, 0.015, size=n)
    return pd.DataFrame({
        "trade_date": dates,
        "S_t": S,
        "S_model": np.clip(S + rng.normal(0, 0.08, size=n), -1.0, 1.0),
        "n_news": rng.integers(5, 40, size=n),
        "avg_return": R,
        "log_volume": V,
        "avg_range": G,
    })


def test_weekly_motifs() -> None:
    assert classify_weekly_motif(np.array([-0.4, -0.2, 0.0, 0.2, 0.5])) == "Persistent_Up"
    assert classify_weekly_motif(np.array([0.5, 0.3, 0.1, -0.1, -0.4])) == "Persistent_Down"
    assert classify_weekly_motif(np.array([0.2, -0.1, -0.3, 0.0, 0.35])) == "V_Reversal_Up"
    assert classify_weekly_motif(np.array([-0.2, 0.1, 0.35, 0.05, -0.25])) == "Inverted_V_Fade"
    assert classify_weekly_motif(np.array([0.0, 0.005, -0.003, 0.002, 0.001])) == "Flat_Neutral"


def test_zero_lookahead_leakage() -> None:
    df = _make_synthetic_banking_df(120)
    ds1 = build_weekly_pattern_dataset(df, pattern_window=5)
    # Thay đổi giá trị ngày cuối cùng: không được làm đổi bất kỳ hàng đặc trưng nào trước ngày cuối
    df2 = df.copy()
    df2.loc[len(df2) - 1, ["S_t", "avg_return", "log_volume"]] = [0.99, 0.25, 25.0]
    ds2 = build_weekly_pattern_dataset(df2, pattern_window=5)
    assert np.allclose(ds1.X_sent, ds2.X_sent), "Phát hiện rò rỉ dữ liệu tương lai trong X_sent!"
    assert np.allclose(ds1.X_mkt, ds2.X_mkt), "Phát hiện rò rỉ dữ liệu tương lai trong X_mkt!"


def test_academic_metrics() -> None:
    rng = np.random.default_rng(7)
    n = 150
    y_prev = rng.normal(0, 1, size=n)
    y_true = 0.4 * y_prev + rng.normal(0, 0.5, size=n)
    y_good = 0.4 * y_prev + rng.normal(0, 0.15, size=n)
    y_bad = rng.normal(0, 1.2, size=n)

    pt = compute_point_metrics(y_true, y_good, y_prev=y_prev)
    assert pt["rmse"] < compute_point_metrics(y_true, y_bad, y_prev=y_prev)["rmse"]
    assert np.isfinite(pt["r2_oos"]) and np.isfinite(pt["theil_u2"])

    dr = compute_directional_metrics(y_true, y_good, y_prev=y_prev)
    assert dr["hit_rate_delta"] > 0.65 and dr["pt_pvalue"] < 0.05

    dm = diebold_mariano_hln_test(y_true - y_bad, y_true - y_good, h=1)
    assert dm["dm_stat"] > 0 and dm["dm_pvalue"] < 0.05

    cw = clark_west_test(y_true, y_bad, y_good, h=1)
    assert np.isfinite(cw["cw_stat"]) and cw["cw_pvalue"] < 0.05

    mz = mincer_zarnowitz_test(y_true, y_good)
    assert np.isfinite(mz["mz_beta"]) and np.isfinite(mz["mz_pvalue"])

    lb = ljung_box_test(y_true - y_good, lags=[5, 10])
    assert np.isfinite(lb["lb_q_lag5"]) and np.isfinite(lb["lb_p_lag10"])

    jb = jarque_bera_diagnostics(y_true - y_good)
    assert np.isfinite(jb["jb_stat"])

    adf = adf_stationarity_test(y_true, max_lags=4)
    assert np.isfinite(adf["adf_stat"])

    gr = granger_causality_test(y_prev, y_true, max_lag=3)
    assert gr["best_lag"] is not None

    econ = compute_economic_backtest(y_true * 0.01, y_good * 0.01, transaction_cost_bps=15.0)
    assert np.isfinite(econ["long_short"]["sharpe"])


def test_end_to_end_cli() -> None:
    df = _make_synthetic_banking_df(260)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = tmp_path / "synthetic_banking_sentiment.csv"
        out_dir = tmp_path / "out_report"
        df.to_csv(csv_path, index=False)

        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "10_ann_sentiment_dynamics.py"),
            "--input", str(csv_path),
            "--outdir", str(out_dir),
            "--train-window", "140",
            "--step-size", "25",
            "--test-size", "80",
            "--quick",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"CLI thất bại:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert (out_dir / "ann_academic_report.md").exists()
        assert (out_dir / "ann_academic_report.json").exists()
        for plot_name in (
            "01_oos_forecast_trajectories.png",
            "02_model_benchmark_comparison.png",
            "03_rolling_window_performance.png",
            "04_sentiment_motif_reactions.png",
            "05_ann_reaction_sensitivity.png",
            "06_economic_backtest_equity.png",
        ):
            assert (out_dir / plot_name).exists(), f"Thiếu biểu đồ {plot_name}"


if __name__ == "__main__":
    test_weekly_motifs()
    test_zero_lookahead_leakage()
    test_academic_metrics()
    test_end_to_end_cli()
    print("[OK] Tất cả các bài kiểm thử test_ann_dynamics.py đã vượt qua!")

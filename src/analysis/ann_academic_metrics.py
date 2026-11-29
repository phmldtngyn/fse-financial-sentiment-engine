# -*- coding: utf-8 -*-
"""
src/analysis/ann_academic_metrics.py
====================================
Bộ chỉ số kiểm định học thuật cho dự báo chuỗi thời gian tài chính và động lực
Cảm xúc – Thanh khoản – Lợi suất ngành ngân hàng.

Bao gồm:
1. Độ chính xác điểm (Point Forecast Accuracy):
   - RMSE, MAE, MedAE, sMAPE
   - Out-of-Sample R^2 (Campbell & Thompson, 2008)
   - Theil's U1 & U2 (so với Random Walk)
   - Pearson r, Spearman rho (+ p-value)
2. Kiểm định xu hướng & thời điểm thị trường (Directional & Timing Tests):
   - Directional Accuracy (Hit Rate mức và sai phân)
   - Precision, Recall, F1-macro (Up vs Down)
   - Pesaran–Timmermann (1992) non-parametric directional test
   - Henriksson–Merton (1981) market timing test
3. Kiểm định so sánh mô hình (Statistical Model Comparison):
   - Diebold–Mariano (1995) kèm hiệu chỉnh mẫu nhỏ Harvey–Leybourne–Newbold (1997)
     và phương sai Newey–West HAC
   - Clark–West (2007) cho cặp mô hình lồng nhau (nested models)
4. Chẩn đoán phần dư & hiệu quả dự báo (Forecast Efficiency & Residual Diagnostics):
   - Mincer–Zarnowitz (1969) regression (alpha=0, beta=1 joint Wald F-test)
   - Ljung–Box Q-test (tự tương quan phần dư ở các bậc trễ)
   - Jarque–Bera test (phân phối chuẩn, skewness, excess kurtosis)
5. Chẩn đoán kinh tế lượng chuỗi gốc:
   - Augmented Dickey–Fuller (ADF) stationarity check (pure NumPy/SciPy)
   - Bivariate Granger Causality F-test (lags 1..max_lag)
6. Đánh giá giá trị kinh tế (Economic Value / Trading Backtest):
   - Long-Short & Long-Only vs Buy-and-Hold có trừ chi phí giao dịch (bps):
     Annualized Return, Volatility, Sharpe, Sortino, Max Drawdown, Calmar, Win Rate, Profit Factor.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def significance_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def _newey_west_var(d: np.ndarray, max_lag: int) -> float:
    """Ước lượng phương sai dài hạn Newey-West HAC cho chuỗi 1D."""
    n = len(d)
    if n <= 1:
        return float("nan")
    dm = d - np.mean(d)
    gamma0 = float(np.dot(dm, dm) / n)
    var = gamma0
    L = max(0, min(int(max_lag), n - 1))
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        cov_k = float(np.dot(dm[k:], dm[:-k]) / n)
        var += 2.0 * w * cov_k
    return max(var, 0.0)


# --------------------------------------------------------------------------- #
# 1. Point Forecast Accuracy
# --------------------------------------------------------------------------- #
def compute_point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prev: np.ndarray | None = None,
    y_train_mean: np.ndarray | None = None,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if y_prev is not None:
        ypr = np.asarray(y_prev, dtype=float)
        mask = mask & np.isfinite(ypr)
    else:
        ypr = None
    if y_train_mean is not None:
        ytm = np.asarray(y_train_mean, dtype=float)
        mask = mask & np.isfinite(ytm)
    else:
        ytm = None

    yt = yt[mask]
    yp = yp[mask]
    n = len(yt)
    if n < 3:
        return {k: float("nan") for k in (
            "n", "rmse", "mae", "medae", "smape", "r2_oos",
            "theil_u1", "theil_u2", "pearson_r", "pearson_p",
            "spearman_rho", "spearman_p", "bias"
        )}

    err = yt - yp
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    medae = float(np.median(np.abs(err)))
    bias = float(np.mean(yp - yt))

    denom_smape = np.abs(yt) + np.abs(yp) + 1e-12
    smape = float(np.mean(2.0 * np.abs(err) / denom_smape))

    # Campbell & Thompson (2008) Out-of-Sample R^2
    if ytm is not None:
        bench_mse = float(np.mean((yt - ytm[mask]) ** 2))
    else:
        bench_mse = float(np.var(yt, ddof=0))
    r2_oos = float(1.0 - mse / bench_mse) if bench_mse > 1e-15 else float("nan")

    # Theil's U1
    denom_u1 = float(np.sqrt(np.mean(yt ** 2)) + np.sqrt(np.mean(yp ** 2)))
    theil_u1 = float(rmse / denom_u1) if denom_u1 > 1e-15 else float("nan")

    # Theil's U2 (so với Naive Random Walk y_hat = y_{t-1})
    if ypr is not None:
        rw_mse = float(np.mean((yt - ypr[mask]) ** 2))
        theil_u2 = float(np.sqrt(mse / rw_mse)) if rw_mse > 1e-15 else float("nan")
    else:
        theil_u2 = float("nan")

    # Pearson & Spearman
    if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pr, pp = stats.pearsonr(yt, yp)
        sr, sp = stats.spearmanr(yt, yp)
    else:
        pr, pp, sr, sp = float("nan"), float("nan"), float("nan"), float("nan")

    return {
        "n": float(n),
        "rmse": rmse,
        "mae": mae,
        "medae": medae,
        "smape": smape,
        "r2_oos": r2_oos,
        "theil_u1": theil_u1,
        "theil_u2": theil_u2,
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
        "bias": bias,
    }


# --------------------------------------------------------------------------- #
# 2. Directional & Market Timing Tests (PT 1992, HM 1981)
# --------------------------------------------------------------------------- #
def pesaran_timmermann_test(actual_dir: np.ndarray, pred_dir: np.ndarray) -> dict[str, float]:
    """
    Pesaran & Timmermann (1992) non-parametric test of predictive failure /
    directional accuracy.
    actual_dir, pred_dir: mảng nhị phân {0, 1} (1 = tăng / dương, 0 = giảm / âm).
    """
    a = np.asarray(actual_dir, dtype=float)
    f = np.asarray(pred_dir, dtype=float)
    mask = np.isfinite(a) & np.isfinite(f)
    a, f = a[mask], f[mask]
    n = len(a)
    if n < 10:
        return {"pt_stat": float("nan"), "pt_pvalue": float("nan"), "hit_rate": float("nan")}

    p_y = float(np.mean(a == 1))
    p_x = float(np.mean(f == 1))
    p_hat = float(np.mean(a == f))
    p_star = p_y * p_x + (1.0 - p_y) * (1.0 - p_x)

    var_p_hat = p_star * (1.0 - p_star) / n
    term1 = ((2.0 * p_y - 1.0) ** 2) * p_x * (1.0 - p_x) / n
    term2 = ((2.0 * p_x - 1.0) ** 2) * p_y * (1.0 - p_y) / n
    term3 = 4.0 * p_y * p_x * (1.0 - p_y) * (1.0 - p_x) / (n ** 2)
    var_p_star = term1 + term2 + term3

    denom = var_p_hat - var_p_star
    if denom <= 1e-15:
        return {"pt_stat": float("nan"), "pt_pvalue": float("nan"), "hit_rate": p_hat}
    stat = (p_hat - p_star) / math.sqrt(denom)
    # Kiểm định 1 phía (H1: dự báo chiều tốt hơn ngẫu nhiên) và 2 phía
    p_val_one = float(stats.norm.sf(stat))
    return {"pt_stat": float(stat), "pt_pvalue": p_val_one, "hit_rate": p_hat}


def henriksson_merton_test(actual_dir: np.ndarray, pred_dir: np.ndarray) -> dict[str, float]:
    """
    Henriksson & Merton (1981) market timing test:
    p1 + p2 - 1 > 0, với p1 = P(pred=1 | actual=1), p2 = P(pred=0 | actual=0).
    Sử dụng Fisher exact test (1-sided greater) tương đương phân phối siêu bội.
    """
    a = np.asarray(actual_dir, dtype=int)
    f = np.asarray(pred_dir, dtype=int)
    n = len(a)
    if n < 10:
        return {"hm_skill": float("nan"), "hm_pvalue": float("nan")}
    tp = int(np.sum((a == 1) & (f == 1)))
    fn = int(np.sum((a == 1) & (f == 0)))
    fp = int(np.sum((a == 0) & (f == 1)))
    tn = int(np.sum((a == 0) & (f == 0)))
    p1 = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    p2 = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    skill = (p1 + p2 - 1.0) if (np.isfinite(p1) and np.isfinite(p2)) else float("nan")
    try:
        _, p_val = stats.fisher_exact([[tp, fn], [fp, tn]], alternative="greater")
    except Exception:
        p_val = float("nan")
    return {"hm_skill": float(skill), "hm_pvalue": float(p_val)}


def compute_directional_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prev: np.ndarray | None = None,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if y_prev is not None:
        ypr = np.asarray(y_prev, dtype=float)
        mask = mask & np.isfinite(ypr)
    else:
        ypr = None

    yt, yp = yt[mask], yp[mask]
    if len(yt) < 5:
        return {k: float("nan") for k in (
            "hit_rate_level", "hit_rate_delta", "precision_up", "recall_up",
            "f1_macro_dir", "pt_stat", "pt_pvalue", "hm_skill", "hm_pvalue"
        )}

    # Level sign (useful for returns & centered S_t)
    hit_level = float(np.mean((yt >= 0) == (yp >= 0)))

    # Change sign (useful for all series including log_volume & S_t dynamics)
    if ypr is not None:
        dy_t = yt - ypr[mask]
        dy_p = yp - ypr[mask]
        a_dir = (dy_t > 0).astype(int)
        f_dir = (dy_p > 0).astype(int)
    else:
        a_dir = (yt > 0).astype(int)
        f_dir = (yp > 0).astype(int)

    hit_delta = float(np.mean(a_dir == f_dir))
    tp = int(np.sum((a_dir == 1) & (f_dir == 1)))
    fp = int(np.sum((a_dir == 0) & (f_dir == 1)))
    fn = int(np.sum((a_dir == 1) & (f_dir == 0)))
    tn = int(np.sum((a_dir == 0) & (f_dir == 0)))

    prec_up = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_up = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_up = (2 * prec_up * rec_up / (prec_up + rec_up)) if (prec_up + rec_up) > 0 else 0.0

    prec_dn = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_dn = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_dn = (2 * prec_dn * rec_dn / (prec_dn + rec_dn)) if (prec_dn + rec_dn) > 0 else 0.0
    f1_macro = 0.5 * (f1_up + f1_dn)

    pt = pesaran_timmermann_test(a_dir, f_dir)
    hm = henriksson_merton_test(a_dir, f_dir)

    return {
        "hit_rate_level": hit_level,
        "hit_rate_delta": hit_delta,
        "precision_up": float(prec_up),
        "recall_up": float(rec_up),
        "f1_macro_dir": float(f1_macro),
        "pt_stat": pt["pt_stat"],
        "pt_pvalue": pt["pt_pvalue"],
        "hm_skill": hm["hm_skill"],
        "hm_pvalue": hm["hm_pvalue"],
    }


# --------------------------------------------------------------------------- #
# 3. Pairwise Statistical Tests (Diebold-Mariano HLN + Clark-West)
# --------------------------------------------------------------------------- #
def diebold_mariano_hln_test(
    e_bench: np.ndarray,
    e_model: np.ndarray,
    h: int = 1,
    loss: str = "mse",
) -> dict[str, float]:
    """
    Diebold & Mariano (1995) với hiệu chỉnh mẫu nhỏ Harvey–Leybourne–Newbold (1997).
    d_t = L(e_bench_t) - L(e_model_t).
    DM > 0 (p < 0.05) => mô hình đề xuất (e_model) có sai số thấp hơn có ý nghĩa thống kê.
    """
    e1 = np.asarray(e_bench, dtype=float)
    e2 = np.asarray(e_model, dtype=float)
    mask = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[mask], e2[mask]
    n = len(e1)
    if n < 10:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan"), "mean_loss_diff": float("nan")}

    if loss == "mae":
        d = np.abs(e1) - np.abs(e2)
    else:
        d = (e1 ** 2) - (e2 ** 2)

    dbar = float(np.mean(d))
    hac_var = _newey_west_var(d, max_lag=max(1, h - 1))
    se = math.sqrt(hac_var / n) if hac_var > 0 else float("nan")
    if not np.isfinite(se) or se <= 1e-15:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan"), "mean_loss_diff": dbar}

    dm_raw = dbar / se
    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment
    hln_factor = math.sqrt(max((n + 1 - 2 * h + (h * (h - 1)) / n) / n, 1e-9))
    dm_hln = dm_raw * hln_factor
    p_two = float(2.0 * stats.t.sf(abs(dm_hln), df=n - 1))
    return {"dm_stat": float(dm_hln), "dm_pvalue": p_two, "mean_loss_diff": dbar}


def clark_west_test(
    y_true: np.ndarray,
    y_hat_restricted: np.ndarray,
    y_hat_unrestricted: np.ndarray,
    h: int = 1,
) -> dict[str, float]:
    """
    Clark & West (2007) MSPE-adjusted test cho cặp mô hình lồng nhau (nested models):
    f_t = (y_t - y_hat_r)^2 - [(y_t - y_hat_u)^2 - (y_hat_r - y_hat_u)^2].
    H0: equal MSPE; H1: mô hình mở rộng (unrestricted) dự báo tốt hơn (1-sided right tail).
    """
    yt = np.asarray(y_true, dtype=float)
    yr = np.asarray(y_hat_restricted, dtype=float)
    yu = np.asarray(y_hat_unrestricted, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yr) & np.isfinite(yu)
    yt, yr, yu = yt[mask], yr[mask], yu[mask]
    n = len(yt)
    if n < 10:
        return {"cw_stat": float("nan"), "cw_pvalue": float("nan")}

    f = (yt - yr) ** 2 - ((yt - yu) ** 2 - (yr - yu) ** 2)
    fbar = float(np.mean(f))
    hac_var = _newey_west_var(f, max_lag=max(1, h - 1))
    se = math.sqrt(hac_var / n) if hac_var > 0 else float("nan")
    if not np.isfinite(se) or se <= 1e-15:
        return {"cw_stat": float("nan"), "cw_pvalue": float("nan")}

    cw_stat = fbar / se
    # Clark-West khuyến nghị kiểm định 1 phía chuẩn tắc (standard normal right-tail)
    p_one = float(stats.norm.sf(cw_stat))
    return {"cw_stat": float(cw_stat), "cw_pvalue": p_one}


# --------------------------------------------------------------------------- #
# 4. Residual & Efficiency Diagnostics (Mincer-Zarnowitz, Ljung-Box, JB)
# --------------------------------------------------------------------------- #
def mincer_zarnowitz_test(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """
    Mincer & Zarnowitz (1969) forecast efficiency regression:
    y_t = alpha + beta * y_hat_t + eps_t.
    Joint Wald F-test cho H0: alpha = 0 và beta = 1.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    n = len(yt)
    if n < 10 or np.std(yp) < 1e-12:
        return {
            "mz_alpha": float("nan"), "mz_beta": float("nan"),
            "mz_r2": float("nan"), "mz_f_stat": float("nan"), "mz_pvalue": float("nan")
        }

    X = np.column_stack([np.ones(n), yp])
    theta, *_ = np.linalg.lstsq(X, yt, rcond=None)
    alpha, beta = float(theta[0]), float(theta[1])
    resid = yt - X @ theta
    sse_u = float(np.dot(resid, resid))
    sst = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - sse_u / sst) if sst > 1e-15 else float("nan")

    # Restricted model: alpha=0, beta=1 => resid_r = y_t - y_hat_t
    resid_r = yt - yp
    sse_r = float(np.dot(resid_r, resid_r))
    q = 2
    df2 = n - 2
    if sse_u <= 1e-15 or df2 <= 0:
        f_stat, p_val = float("nan"), float("nan")
    else:
        f_stat = ((sse_r - sse_u) / q) / (sse_u / df2)
        f_stat = max(float(f_stat), 0.0)
        p_val = float(stats.f.sf(f_stat, q, df2))

    return {
        "mz_alpha": alpha,
        "mz_beta": beta,
        "mz_r2": r2,
        "mz_f_stat": f_stat,
        "mz_pvalue": p_val,
    }


def ljung_box_test(residuals: np.ndarray, lags: list[int] | None = None) -> dict[str, float]:
    """Ljung–Box Q-test kiểm tra tự tương quan phần dư."""
    if lags is None:
        lags = [5, 10]
    e = np.asarray(residuals, dtype=float)
    e = e[np.isfinite(e)]
    n = len(e)
    out: dict[str, float] = {}
    if n < 15 or np.std(e) < 1e-12:
        for lag in lags:
            out[f"lb_q_lag{lag}"] = float("nan")
            out[f"lb_p_lag{lag}"] = float("nan")
        return out

    em = e - np.mean(e)
    denom = float(np.dot(em, em))
    max_l = max(lags)
    acfs = []
    for k in range(1, max_l + 1):
        if k >= n:
            acfs.append(0.0)
        else:
            acfs.append(float(np.dot(em[k:], em[:-k]) / denom))

    for lag in lags:
        if lag >= n - 1:
            out[f"lb_q_lag{lag}"] = float("nan")
            out[f"lb_p_lag{lag}"] = float("nan")
            continue
        q_stat = n * (n + 2.0) * sum((acfs[k - 1] ** 2) / (n - k) for k in range(1, lag + 1))
        p_val = float(stats.chi2.sf(q_stat, df=lag))
        out[f"lb_q_lag{lag}"] = float(q_stat)
        out[f"lb_p_lag{lag}"] = p_val
    return out


def jarque_bera_diagnostics(residuals: np.ndarray) -> dict[str, float]:
    e = np.asarray(residuals, dtype=float)
    e = e[np.isfinite(e)]
    if len(e) < 10 or np.std(e) < 1e-12:
        return {
            "jb_stat": float("nan"), "jb_pvalue": float("nan"),
            "skewness": float("nan"), "excess_kurtosis": float("nan"),
        }
    jb_stat, jb_p = stats.jarque_bera(e)
    return {
        "jb_stat": float(jb_stat),
        "jb_pvalue": float(jb_p),
        "skewness": float(stats.skew(e)),
        "excess_kurtosis": float(stats.kurtosis(e, fisher=True)),
    }


# --------------------------------------------------------------------------- #
# 5. Pre-Modeling Econometric Diagnostics (ADF & Granger Causality)
# --------------------------------------------------------------------------- #
def adf_stationarity_test(series: np.ndarray, max_lags: int = 5) -> dict[str, float | str]:
    """
    Kiểm định tính dừng Augmented Dickey–Fuller (constant, no trend):
    Delta y_t = alpha + gamma * y_{t-1} + sum_{i=1}^p beta_i Delta y_{t-i} + eps_t.
    Chọn lag p tối ưu theo AIC (0..max_lags).
    Ngưỡng tới hạn MacKinnon (1994) với constant (n lớn):
      1%: -3.43, 5%: -2.86, 10%: -2.57.
    """
    y = np.asarray(series, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < max_lags + 20:
        return {"adf_stat": float("nan"), "best_lag": 0, "stationary_5pct": "unknown"}

    dy = np.diff(y)
    best_aic = float("inf")
    best_res: tuple[float, int] = (float("nan"), 0)

    for p in range(0, max_lags + 1):
        start = p
        target = dy[start:]
        y_lag1 = y[start:n - 1]
        cols = [np.ones(len(target)), y_lag1]
        for k in range(1, p + 1):
            cols.append(dy[start - k:len(dy) - k])
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, target, rcond=None)
        resid = target - X @ beta
        m, k_params = X.shape
        rss = float(np.dot(resid, resid))
        if rss <= 1e-18 or m <= k_params:
            continue
        aic = m * math.log(rss / m) + 2 * k_params
        if aic < best_aic:
            sigma2 = rss / (m - k_params)
            cov = sigma2 * np.linalg.pinv(X.T @ X)
            se_gamma = math.sqrt(max(float(cov[1, 1]), 1e-18))
            t_stat = float(beta[1] / se_gamma)
            best_aic = aic
            best_res = (t_stat, p)

    adf_stat, best_lag = best_res
    if not np.isfinite(adf_stat):
        verdict = "unknown"
    elif adf_stat < -3.43:
        verdict = "Stationary (p < 0.01)"
    elif adf_stat < -2.86:
        verdict = "Stationary (p < 0.05)"
    elif adf_stat < -2.57:
        verdict = "Weakly Stationary (p < 0.10)"
    else:
        verdict = "Non-Stationary (p >= 0.10)"

    return {"adf_stat": adf_stat, "best_lag": int(best_lag), "stationary_verdict": verdict}


def granger_causality_test(
    x_cause: np.ndarray,
    y_effect: np.ndarray,
    max_lag: int = 5,
) -> dict[str, Any]:
    """
    Kiểm định nhân quả Granger song biến (OLS F-test) từ x_cause -> y_effect
    trên các bậc trễ 1..max_lag. Trả về bậc trễ có p-value nhỏ nhất và bảng từng lag.
    """
    x = np.asarray(x_cause, dtype=float)
    y = np.asarray(y_effect, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(y)
    lag_results = []

    for lag in range(1, max_lag + 1):
        if n <= 2 * lag + 10:
            continue
        Y = y[lag:]
        m = len(Y)
        X_r = np.column_stack([np.ones(m)] + [y[lag - k:n - k] for k in range(1, lag + 1)])
        X_u = np.column_stack([X_r] + [x[lag - k:n - k] for k in range(1, lag + 1)])

        br, *_ = np.linalg.lstsq(X_r, Y, rcond=None)
        bu, *_ = np.linalg.lstsq(X_u, Y, rcond=None)
        rss_r = float(np.sum((Y - X_r @ br) ** 2))
        rss_u = float(np.sum((Y - X_u @ bu) ** 2))
        df2 = m - X_u.shape[1]
        if rss_u <= 1e-18 or df2 <= 0:
            continue
        f_stat = max(((rss_r - rss_u) / lag) / (rss_u / df2), 0.0)
        p_val = float(stats.f.sf(f_stat, lag, df2))
        lag_results.append({"lag": lag, "f_stat": float(f_stat), "p_value": p_val})

    if not lag_results:
        return {"best_lag": None, "best_f": float("nan"), "best_p": float("nan"), "lags": []}

    best = min(lag_results, key=lambda r: r["p_value"])
    return {
        "best_lag": best["lag"],
        "best_f": best["f_stat"],
        "best_p": best["p_value"],
        "lags": lag_results,
    }


# --------------------------------------------------------------------------- #
# 6. Economic Value Backtest (Banking Sector Return Forecast)
# --------------------------------------------------------------------------- #
def compute_economic_backtest(
    actual_returns: np.ndarray,
    pred_returns: np.ndarray,
    transaction_cost_bps: float = 15.0,
    annualization_factor: int = 252,
) -> dict[str, dict[str, float] | np.ndarray]:
    """
    Đánh giá giá trị kinh tế (Economic Value) của tín hiệu dự báo lợi suất ngành ngân hàng:
    - Long-Short: vị thế +1 nếu r_hat > 0, -1 nếu r_hat < 0.
    - Long-Only: vị thế +1 nếu r_hat > 0, 0 (tiền mặt) nếu r_hat <= 0.
    - Buy-and-Hold: vị thế luôn +1.
    """
    r = np.asarray(actual_returns, dtype=float)
    r_hat = np.asarray(pred_returns, dtype=float)
    mask = np.isfinite(r) & np.isfinite(r_hat)
    r, r_hat = r[mask], r_hat[mask]
    tc = transaction_cost_bps / 10000.0

    def _eval_strategy(positions: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        if len(positions) < 5:
            return {k: float("nan") for k in (
                "cum_return", "ann_return", "ann_vol", "sharpe", "sortino",
                "max_drawdown", "calmar", "win_rate", "profit_factor", "avg_daily_turnover"
            )}, np.ones(len(positions))
        pos_prev = np.concatenate([[0.0], positions[:-1]])
        turnover = np.abs(positions - pos_prev)
        net_ret = positions * r - tc * turnover
        equity = np.cumprod(1.0 + net_ret)
        cum_ret = float(equity[-1] - 1.0)
        n_days = len(net_ret)
        ann_ret = float((equity[-1] ** (annualization_factor / max(n_days, 1))) - 1.0) if equity[-1] > 0 else -1.0
        ann_vol = float(np.std(net_ret, ddof=1) * math.sqrt(annualization_factor))
        sharpe = float((np.mean(net_ret) / (np.std(net_ret, ddof=1) + 1e-12)) * math.sqrt(annualization_factor))

        downside = net_ret[net_ret < 0]
        down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 1e-12
        sortino = float((np.mean(net_ret) / (down_std + 1e-12)) * math.sqrt(annualization_factor))

        running_max = np.maximum.accumulate(equity)
        drawdown = (equity / np.maximum(running_max, 1e-12)) - 1.0
        max_dd = float(np.min(drawdown))
        calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else float("nan")

        active = net_ret[positions != 0]
        win_rate = float(np.mean(active > 0)) if len(active) > 0 else float("nan")
        gains = float(np.sum(active[active > 0]))
        losses = float(abs(np.sum(active[active < 0])))
        profit_factor = float(gains / losses) if losses > 1e-12 else float("nan")

        return {
            "cum_return": cum_ret,
            "ann_return": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_dd,
            "calmar": calmar,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "avg_daily_turnover": float(np.mean(turnover)),
        }, equity

    pos_ls = np.where(r_hat > 0, 1.0, np.where(r_hat < 0, -1.0, 0.0))
    pos_lo = np.where(r_hat > 0, 1.0, 0.0)
    pos_bh = np.ones_like(r)

    m_ls, eq_ls = _eval_strategy(pos_ls)
    m_lo, eq_lo = _eval_strategy(pos_lo)
    m_bh, eq_bh = _eval_strategy(pos_bh)

    return {
        "long_short": m_ls,
        "long_only": m_lo,
        "buy_and_hold": m_bh,
        "equity_long_short": eq_ls,
        "equity_long_only": eq_lo,
        "equity_buy_and_hold": eq_bh,
    }


def evaluate_model_suite(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    y_prev: np.ndarray,
    y_train_mean: np.ndarray,
    primary_model: str = "ANN_Sliding_Full",
    dm_horizon: int = 1,
    ljung_box_lags: list[int] | None = None,
) -> dict[str, Any]:
    """Đánh giá đầy đủ tất cả mô hình trên cùng 1 tập ngày OOS cho 1 biến mục tiêu."""
    metrics_rows = []
    for name, y_hat in preds_by_model.items():
        pt = compute_point_metrics(y_true, y_hat, y_prev=y_prev, y_train_mean=y_train_mean)
        dr = compute_directional_metrics(y_true, y_hat, y_prev=y_prev)
        mz = mincer_zarnowitz_test(y_true, y_hat)
        resid = y_true - y_hat
        lb = ljung_box_test(resid, lags=ljung_box_lags)
        jb = jarque_bera_diagnostics(resid)
        metrics_rows.append({"model": name, **pt, **dr, **mz, **lb, **jb})

    pairwise_rows = []
    if primary_model in preds_by_model:
        y_prim = preds_by_model[primary_model]
        e_prim = y_true - y_prim
        nested_candidates = {"ANN_No_Sentiment_Pattern", "AR_Lag5", "Historical_Mean"}
        for name, y_hat in preds_by_model.items():
            if name == primary_model:
                continue
            e_bench = y_true - y_hat
            dm_mse = diebold_mariano_hln_test(e_bench, e_prim, h=dm_horizon, loss="mse")
            dm_mae = diebold_mariano_hln_test(e_bench, e_prim, h=dm_horizon, loss="mae")
            if name in nested_candidates:
                cw = clark_west_test(y_true, y_hat, y_prim, h=dm_horizon)
            else:
                cw = {"cw_stat": float("nan"), "cw_pvalue": float("nan")}
            pairwise_rows.append({
                "benchmark": name,
                "proposed": primary_model,
                "dm_mse_stat": dm_mse["dm_stat"],
                "dm_mse_pvalue": dm_mse["dm_pvalue"],
                "dm_mse_sig": significance_stars(dm_mse["dm_pvalue"]),
                "dm_mae_stat": dm_mae["dm_stat"],
                "dm_mae_pvalue": dm_mae["dm_pvalue"],
                "dm_mae_sig": significance_stars(dm_mae["dm_pvalue"]),
                "cw_stat": cw["cw_stat"],
                "cw_pvalue": cw["cw_pvalue"],
                "cw_sig": significance_stars(cw["cw_pvalue"]),
            })

    return {
        "metrics_table": pd.DataFrame(metrics_rows),
        "pairwise_tests": pd.DataFrame(pairwise_rows),
    }

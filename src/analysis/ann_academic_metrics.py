# -*- coding: utf-8 -*-
"""
src/analysis/ann_academic_metrics.py (v4 — 1-Step Net-of-Cost + CQR + DSR)
==========================================================================
Nâng cấp v4:
- Bổ sung **Deflated Sharpe Ratio (DSR — Bailey & López de Prado, 2014)** hiệu chỉnh
  đồng thời độ lệch (skewness), độ nhọn (kurtosis) và số phép thử (multiple testing).
- Đánh giá trực tiếp **1-Step End-to-End Net-of-Cost ANN** (tỷ trọng w_t học thẳng từ
  hàm loss trừ phí 15 bps/chiều theo AFA/JoF 2025) so với **2-Step Predict-then-Trade**
  và **Buy & Hold**, kèm bảng độ nhạy phí 0..25 bps/chiều.
- Giữ trọn bộ kiểm định v3: Point, PT/HM, DM-HLN, Clark-West, MCS (Hansen 2011),
  Mincer-Zarnowitz, Ljung-Box, Jarque-Bera, Kupiec (1995), Christoffersen (1998).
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
    ypr = np.asarray(y_prev, dtype=float) if y_prev is not None else None
    ytm = np.asarray(y_train_mean, dtype=float) if y_train_mean is not None else None
    if ypr is not None:
        mask = mask & np.isfinite(ypr)
    if ytm is not None:
        mask = mask & np.isfinite(ytm)

    yt, yp = yt[mask], yp[mask]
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
    smape = float(np.mean(2.0 * np.abs(err) / (np.abs(yt) + np.abs(yp) + 1e-12)))

    bench_mse = float(np.mean((yt - ytm[mask]) ** 2)) if ytm is not None else float(np.var(yt, ddof=0))
    r2_oos = float(1.0 - mse / bench_mse) if bench_mse > 1e-15 else float("nan")

    denom_u1 = float(np.sqrt(np.mean(yt ** 2)) + np.sqrt(np.mean(yp ** 2)))
    theil_u1 = float(rmse / denom_u1) if denom_u1 > 1e-15 else float("nan")

    if ypr is not None:
        rw_mse = float(np.mean((yt - ypr[mask]) ** 2))
        theil_u2 = float(np.sqrt(mse / rw_mse)) if rw_mse > 1e-15 else float("nan")
    else:
        theil_u2 = float("nan")

    if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pr, pp = stats.pearsonr(yt, yp)
        sr, sp = stats.spearmanr(yt, yp)
    else:
        pr, pp, sr, sp = float("nan"), float("nan"), float("nan"), float("nan")

    return {
        "n": float(n), "rmse": rmse, "mae": mae, "medae": medae, "smape": smape,
        "r2_oos": r2_oos, "theil_u1": theil_u1, "theil_u2": theil_u2,
        "pearson_r": float(pr), "pearson_p": float(pp),
        "spearman_rho": float(sr), "spearman_p": float(sp), "bias": bias,
    }


# --------------------------------------------------------------------------- #
# 2. Directional & Market Timing Tests
# --------------------------------------------------------------------------- #
def pesaran_timmermann_test(actual_dir: np.ndarray, pred_dir: np.ndarray) -> dict[str, float]:
    a = np.asarray(actual_dir, dtype=float)
    f = np.asarray(pred_dir, dtype=float)
    mask = np.isfinite(a) & np.isfinite(f)
    a, f = a[mask], f[mask]
    n = len(a)
    if n < 10:
        return {"pt_stat": float("nan"), "pt_pvalue": float("nan"), "hit_rate": float("nan")}
    p_y, p_x, p_hat = float(np.mean(a == 1)), float(np.mean(f == 1)), float(np.mean(a == f))
    p_star = p_y * p_x + (1.0 - p_y) * (1.0 - p_x)
    var_p_hat = p_star * (1.0 - p_star) / n
    var_p_star = (
        ((2.0 * p_y - 1.0) ** 2) * p_x * (1.0 - p_x) / n
        + ((2.0 * p_x - 1.0) ** 2) * p_y * (1.0 - p_y) / n
        + 4.0 * p_y * p_x * (1.0 - p_y) * (1.0 - p_x) / (n ** 2)
    )
    denom = var_p_hat - var_p_star
    if denom <= 1e-15:
        return {"pt_stat": float("nan"), "pt_pvalue": float("nan"), "hit_rate": p_hat}
    stat = (p_hat - p_star) / math.sqrt(denom)
    return {"pt_stat": float(stat), "pt_pvalue": float(stats.norm.sf(stat)), "hit_rate": p_hat}


def henriksson_merton_test(actual_dir: np.ndarray, pred_dir: np.ndarray) -> dict[str, float]:
    a = np.asarray(actual_dir, dtype=int)
    f = np.asarray(pred_dir, dtype=int)
    if len(a) < 10:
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
    ypr = np.asarray(y_prev, dtype=float) if y_prev is not None else None
    if ypr is not None:
        mask = mask & np.isfinite(ypr)
    yt, yp = yt[mask], yp[mask]
    if len(yt) < 5:
        return {k: float("nan") for k in (
            "hit_rate_level", "hit_rate_delta", "precision_up", "recall_up",
            "f1_macro_dir", "pt_stat", "pt_pvalue", "hm_skill", "hm_pvalue"
        )}
    hit_level = float(np.mean((yt >= 0) == (yp >= 0)))
    if ypr is not None:
        a_dir = ((yt - ypr[mask]) > 0).astype(int)
        f_dir = ((yp - ypr[mask]) > 0).astype(int)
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

    pt = pesaran_timmermann_test(a_dir, f_dir)
    hm = henriksson_merton_test(a_dir, f_dir)
    return {
        "hit_rate_level": hit_level, "hit_rate_delta": hit_delta,
        "precision_up": float(prec_up), "recall_up": float(rec_up),
        "f1_macro_dir": float(0.5 * (f1_up + f1_dn)),
        "pt_stat": pt["pt_stat"], "pt_pvalue": pt["pt_pvalue"],
        "hm_skill": hm["hm_skill"], "hm_pvalue": hm["hm_pvalue"],
    }


# --------------------------------------------------------------------------- #
# 3. Pairwise Tests (DM-HLN, Clark-West) & Model Confidence Set (Hansen 2011)
# --------------------------------------------------------------------------- #
def diebold_mariano_hln_test(e_bench: np.ndarray, e_model: np.ndarray, h: int = 1, loss: str = "mse") -> dict[str, float]:
    e1 = np.asarray(e_bench, dtype=float)
    e2 = np.asarray(e_model, dtype=float)
    mask = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[mask], e2[mask]
    n = len(e1)
    if n < 10:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan"), "mean_loss_diff": float("nan")}
    d = (np.abs(e1) - np.abs(e2)) if loss == "mae" else ((e1 ** 2) - (e2 ** 2))
    dbar = float(np.mean(d))
    hac_var = _newey_west_var(d, max_lag=max(1, h - 1))
    se = math.sqrt(hac_var / n) if hac_var > 0 else float("nan")
    if not np.isfinite(se) or se <= 1e-15:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan"), "mean_loss_diff": dbar}
    dm_hln = (dbar / se) * math.sqrt(max((n + 1 - 2 * h + (h * (h - 1)) / n) / n, 1e-9))
    return {"dm_stat": float(dm_hln), "dm_pvalue": float(2.0 * stats.t.sf(abs(dm_hln), df=n - 1)), "mean_loss_diff": dbar}


def clark_west_test(y_true: np.ndarray, y_hat_restricted: np.ndarray, y_hat_unrestricted: np.ndarray, h: int = 1) -> dict[str, float]:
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
    return {"cw_stat": float(cw_stat), "cw_pvalue": float(stats.norm.sf(cw_stat))}


def model_confidence_set(
    y_true: np.ndarray, preds_by_model: dict[str, np.ndarray],
    loss: str = "mse", n_bootstrap: int = 800, block_len: int = 5, seed: int = 42,
) -> pd.DataFrame:
    names = list(preds_by_model.keys())
    yt = np.asarray(y_true, dtype=float)
    L = np.column_stack([np.abs(yt - np.asarray(preds_by_model[m], dtype=float)) if loss == "mae" else ((yt - np.asarray(preds_by_model[m], dtype=float)) ** 2) for m in names])
    L = L[np.all(np.isfinite(L), axis=1)]
    n, M = L.shape
    if n < 20 or M < 2:
        return pd.DataFrame({"model": names, "mean_loss": np.nan, "mcs_pvalue": 1.0, "in_mcs_90": True, "in_mcs_95": True})

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_bootstrap, n_blocks))
    boot_idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_bootstrap, -1)[:, :n] % n

    active = list(range(M))
    pvals = np.ones(M, dtype=float)
    p_running_max = 0.0
    while len(active) > 1:
        La = L[:, active]
        d_bar = np.mean(La, axis=0) - np.mean(La)
        La_c = La - np.mean(La, axis=0, keepdims=True)
        boot_means = np.mean(La_c[boot_idx], axis=1)
        boot_d = boot_means - np.mean(boot_means, axis=1, keepdims=True)
        se = np.where(np.std(boot_d, axis=0, ddof=1) < 1e-15, 1e-15, np.std(boot_d, axis=0, ddof=1))
        t_stats = d_bar / se
        p_elim = float(np.mean(np.max(boot_d / se[None, :], axis=1) >= float(np.max(t_stats))))
        p_running_max = max(p_running_max, p_elim)
        pvals[active.pop(int(np.argmax(t_stats)))] = p_running_max
    if active:
        pvals[active[0]] = 1.0

    mean_losses = np.mean(L, axis=0)
    return pd.DataFrame([
        {"model": m, "mean_loss": float(mean_losses[i]), "mcs_pvalue": float(pvals[i]), "in_mcs_90": bool(pvals[i] >= 0.10), "in_mcs_95": bool(pvals[i] >= 0.05)}
        for i, m in enumerate(names)
    ]).sort_values("mcs_pvalue", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 4. Residual & Efficiency Diagnostics + ADF + Granger
# --------------------------------------------------------------------------- #
def mincer_zarnowitz_test(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    n = len(yt)
    if n < 10 or np.std(yp) < 1e-12:
        return {"mz_alpha": float("nan"), "mz_beta": float("nan"), "mz_r2": float("nan"), "mz_f_stat": float("nan"), "mz_pvalue": float("nan")}
    X = np.column_stack([np.ones(n), yp])
    theta, *_ = np.linalg.lstsq(X, yt, rcond=None)
    sse_u = float(np.dot(yt - X @ theta, yt - X @ theta))
    sst = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - sse_u / sst) if sst > 1e-15 else float("nan")
    sse_r = float(np.dot(yt - yp, yt - yp))
    df2 = n - 2
    f_stat = max(float(((sse_r - sse_u) / 2.0) / (sse_u / df2)), 0.0) if (sse_u > 1e-15 and df2 > 0) else float("nan")
    p_val = float(stats.f.sf(f_stat, 2, df2)) if np.isfinite(f_stat) else float("nan")
    return {"mz_alpha": float(theta[0]), "mz_beta": float(theta[1]), "mz_r2": r2, "mz_f_stat": f_stat, "mz_pvalue": p_val}


def ljung_box_test(residuals: np.ndarray, lags: list[int] | None = None) -> dict[str, float]:
    lags = lags or [5, 10]
    e = np.asarray(residuals, dtype=float)
    e = e[np.isfinite(e)]
    n = len(e)
    out: dict[str, float] = {}
    if n < 15 or np.std(e) < 1e-12:
        for lag in lags:
            out[f"lb_q_lag{lag}"], out[f"lb_p_lag{lag}"] = float("nan"), float("nan")
        return out
    em = e - np.mean(e)
    denom = float(np.dot(em, em))
    acfs = [0.0 if k >= n else float(np.dot(em[k:], em[:-k]) / denom) for k in range(1, max(lags) + 1)]
    for lag in lags:
        if lag >= n - 1:
            out[f"lb_q_lag{lag}"], out[f"lb_p_lag{lag}"] = float("nan"), float("nan")
            continue
        q_stat = n * (n + 2.0) * sum((acfs[k - 1] ** 2) / (n - k) for k in range(1, lag + 1))
        out[f"lb_q_lag{lag}"] = float(q_stat)
        out[f"lb_p_lag{lag}"] = float(stats.chi2.sf(q_stat, df=lag))
    return out


def jarque_bera_diagnostics(residuals: np.ndarray) -> dict[str, float]:
    e = np.asarray(residuals, dtype=float)
    e = e[np.isfinite(e)]
    if len(e) < 10 or np.std(e) < 1e-12:
        return {"jb_stat": float("nan"), "jb_pvalue": float("nan"), "skewness": float("nan"), "excess_kurtosis": float("nan")}
    jb_stat, jb_p = stats.jarque_bera(e)
    return {"jb_stat": float(jb_stat), "jb_pvalue": float(jb_p), "skewness": float(stats.skew(e)), "excess_kurtosis": float(stats.kurtosis(e, fisher=True))}


def adf_stationarity_test(series: np.ndarray, max_lags: int = 5) -> dict[str, float | str]:
    y = np.asarray(series, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < max_lags + 20:
        return {"adf_stat": float("nan"), "best_lag": 0, "stationary_verdict": "unknown"}
    dy = np.diff(y)
    best_aic, best_res = float("inf"), (float("nan"), 0)
    for p in range(0, max_lags + 1):
        target, y_lag1 = dy[p:], y[p:n - 1]
        X = np.column_stack([np.ones(len(target)), y_lag1] + [dy[p - k:len(dy) - k] for k in range(1, p + 1)])
        beta, *_ = np.linalg.lstsq(X, target, rcond=None)
        rss = float(np.dot(target - X @ beta, target - X @ beta))
        m, k_params = X.shape
        if rss <= 1e-18 or m <= k_params:
            continue
        aic = m * math.log(rss / m) + 2 * k_params
        if aic < best_aic:
            cov = (rss / (m - k_params)) * np.linalg.pinv(X.T @ X)
            best_aic, best_res = aic, (float(beta[1] / math.sqrt(max(float(cov[1, 1]), 1e-18))), p)
    adf_stat, best_lag = best_res
    verdict = "unknown" if not np.isfinite(adf_stat) else (
        "Stationary (p < 0.01)" if adf_stat < -3.43 else (
            "Stationary (p < 0.05)" if adf_stat < -2.86 else (
                "Weakly Stationary (p < 0.10)" if adf_stat < -2.57 else "Non-Stationary (p >= 0.10)"
            )
        )
    )
    return {"adf_stat": adf_stat, "best_lag": int(best_lag), "stationary_verdict": verdict}


def granger_causality_test(x_cause: np.ndarray, y_effect: np.ndarray, max_lag: int = 5) -> dict[str, Any]:
    x, y = np.asarray(x_cause, dtype=float), np.asarray(y_effect, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n, lag_results = len(y), []
    for lag in range(1, max_lag + 1):
        if n <= 2 * lag + 10:
            continue
        Y = y[lag:]
        m = len(Y)
        X_r = np.column_stack([np.ones(m)] + [y[lag - k:n - k] for k in range(1, lag + 1)])
        X_u = np.column_stack([X_r] + [x[lag - k:n - k] for k in range(1, lag + 1)])
        br, *_ = np.linalg.lstsq(X_r, Y, rcond=None)
        bu, *_ = np.linalg.lstsq(X_u, Y, rcond=None)
        rss_r, rss_u, df2 = float(np.sum((Y - X_r @ br) ** 2)), float(np.sum((Y - X_u @ bu) ** 2)), m - X_u.shape[1]
        if rss_u <= 1e-18 or df2 <= 0:
            continue
        f_stat = max(((rss_r - rss_u) / lag) / (rss_u / df2), 0.0)
        lag_results.append({"lag": lag, "f_stat": float(f_stat), "p_value": float(stats.f.sf(f_stat, lag, df2))})
    if not lag_results:
        return {"best_lag": None, "best_f": float("nan"), "best_p": float("nan"), "lags": []}
    best = min(lag_results, key=lambda r: r["p_value"])
    return {"best_lag": best["lag"], "best_f": best["f_stat"], "best_p": best["p_value"], "lags": lag_results}


# --------------------------------------------------------------------------- #
# 5. Quantile & Tail-Risk (VaR) Academic Backtests (Kupiec 1995, Christoffersen 1998)
# --------------------------------------------------------------------------- #
def evaluate_quantile_tail_risk(
    y_true: np.ndarray, q_preds: np.ndarray, q_bench: np.ndarray, quantiles: list[float] | None = None,
) -> dict[str, Any]:
    qs = quantiles or [0.10, 0.50, 0.90]
    yt, qp, qb = np.asarray(y_true, dtype=float), np.asarray(q_preds, dtype=float), np.asarray(q_bench, dtype=float)
    mask = np.isfinite(yt) & np.all(np.isfinite(qp), axis=1) & np.all(np.isfinite(qb), axis=1)
    yt, qp, qb = yt[mask], qp[mask], qb[mask]
    if len(yt) < 20:
        return {"summary_table": pd.DataFrame()}

    def _pinball(y: np.ndarray, qh: np.ndarray, tau: float) -> float:
        e = y - qh
        return float(np.mean(np.maximum(tau * e, (tau - 1.0) * e)))

    def _winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.20) -> float:
        return float(np.mean((hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)))

    def _kupiec_christoffersen(hits: np.ndarray, alpha: float = 0.10) -> dict[str, float]:
        x, T, eps = int(np.sum(hits)), len(hits), 1e-12
        p_hat = x / T
        ll0 = (T - x) * math.log(max(1.0 - alpha, eps)) + x * math.log(max(alpha, eps))
        ll1 = (T - x) * math.log(max(1.0 - p_hat, eps)) + x * math.log(max(p_hat, eps))
        lr_pof = max(2.0 * (ll1 - ll0), 0.0)
        p_pof = float(stats.chi2.sf(lr_pof, df=1))

        n00 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 0)))
        n01 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 1)))
        n10 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 0)))
        n11 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 1)))
        pi0 = n01 / max(n00 + n01, 1)
        pi1 = n11 / max(n10 + n11, 1)
        pi_all = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
        ll_ind0 = (n00 + n10) * math.log(max(1.0 - pi_all, eps)) + (n01 + n11) * math.log(max(pi_all, eps))
        ll_ind1 = (
            n00 * math.log(max(1.0 - pi0, eps)) + n01 * math.log(max(pi0, eps))
            + n10 * math.log(max(1.0 - pi1, eps)) + n11 * math.log(max(pi1, eps))
        )
        lr_ind = max(2.0 * (ll_ind1 - ll_ind0), 0.0)
        return {
            "breach_count": float(x), "breach_rate": float(p_hat),
            "kupiec_lr": float(lr_pof), "kupiec_p": p_pof,
            "christoffersen_ind_p": float(stats.chi2.sf(lr_ind, df=1)),
            "christoffersen_cc_p": float(stats.chi2.sf(lr_pof + lr_ind, df=2)),
        }

    rows = []
    for label, qarr in [("ANN_v4_CQR_Quantile", qp), ("Empirical_Rolling_Quantile", qb)]:
        pb10, pb50, pb90 = _pinball(yt, qarr[:, 0], qs[0]), _pinball(yt, qarr[:, 1], qs[1]), _pinball(yt, qarr[:, 2], qs[2])
        rows.append({
            "model": label, "pinball_q10": pb10, "pinball_q50": pb50, "pinball_q90": pb90,
            "mean_pinball": (pb10 + pb50 + pb90) / 3.0,
            "pi80_coverage": float(np.mean((yt >= qarr[:, 0]) & (yt <= qarr[:, 2]))),
            "winkler_score_80": _winkler(yt, qarr[:, 0], qarr[:, 2], alpha=0.20),
            **_kupiec_christoffersen((yt < qarr[:, 0]).astype(int), alpha=qs[0]),
        })
    return {"summary_table": pd.DataFrame(rows)}


# --------------------------------------------------------------------------- #
# 6. Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) & Backtest v4
# --------------------------------------------------------------------------- #
def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int = 4,
    annualization_factor: int = 252,
) -> float:
    """
    Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR):
    Trả về xác suất P(SR* > SR_0) sau khi hiệu chỉnh độ lệch (skewness), độ nhọn (kurtosis)
    và sai lệch lựa chọn đa phép thử (n_trials).
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 20 or np.std(r, ddof=1) < 1e-12:
        return float("nan")
    sr_daily = float(np.mean(r) / np.std(r, ddof=1))
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # non-excess kurtosis (normal = 3)

    # Expected max SR under null for n_trials independent strategies (Euler-Mascheroni approx)
    if n_trials <= 1:
        sr0_daily = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr0_daily = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(n - 1, 1))

    denom_var = 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2)
    if denom_var <= 1e-12:
        return float("nan")
    z_dsr = ((sr_daily - sr0_daily) * math.sqrt(n - 1)) / math.sqrt(denom_var)
    return float(stats.norm.cdf(z_dsr))


def _apply_rebalance_band(weights: np.ndarray, band: float = 0.08) -> np.ndarray:
    if band <= 0 or len(weights) == 0:
        return weights.copy()
    out = np.empty_like(weights)
    cur = float(weights[0])
    for t in range(len(weights)):
        if abs(float(weights[t]) - cur) >= band:
            cur = float(weights[t])
        out[t] = cur
    return out


def _eval_position_series(
    r: np.ndarray, positions: np.ndarray, tc_bps: float,
    annualization_factor: int = 252, dsr_n_trials: int = 4,
) -> tuple[dict[str, float], np.ndarray]:
    if len(positions) < 5:
        return {k: float("nan") for k in (
            "cum_return", "ann_return", "ann_vol", "gross_sharpe", "sharpe", "dsr_prob",
            "sortino", "max_drawdown", "calmar", "win_rate", "profit_factor",
            "avg_daily_turnover", "ann_fee_drag"
        )}, np.ones(len(positions))
    tc = tc_bps / 10000.0
    pos_prev = np.concatenate([[0.0], positions[:-1]])
    turnover = np.abs(positions - pos_prev)
    gross_ret = positions * r
    net_ret = gross_ret - tc * turnover
    equity = np.cumprod(1.0 + net_ret)
    cum_ret = float(equity[-1] - 1.0)
    n_days = len(net_ret)
    ann_ret = float((equity[-1] ** (annualization_factor / max(n_days, 1))) - 1.0) if equity[-1] > 0 else -1.0
    ann_vol = float(np.std(net_ret, ddof=1) * math.sqrt(annualization_factor))
    gross_sharpe = float((np.mean(gross_ret) / (np.std(gross_ret, ddof=1) + 1e-12)) * math.sqrt(annualization_factor))
    sharpe = float((np.mean(net_ret) / (np.std(net_ret, ddof=1) + 1e-12)) * math.sqrt(annualization_factor))
    dsr_p = deflated_sharpe_ratio(net_ret, n_trials=dsr_n_trials, annualization_factor=annualization_factor)

    downside = net_ret[net_ret < 0]
    down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 1e-12
    sortino = float((np.mean(net_ret) / (down_std + 1e-12)) * math.sqrt(annualization_factor))

    running_max = np.maximum.accumulate(equity)
    max_dd = float(np.min((equity / np.maximum(running_max, 1e-12)) - 1.0))
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else float("nan")

    active = net_ret[positions > 1e-4]
    win_rate = float(np.mean(active > 0)) if len(active) > 0 else float("nan")
    gains = float(np.sum(active[active > 0]))
    losses = float(abs(np.sum(active[active < 0])))
    profit_factor = float(gains / losses) if losses > 1e-12 else float("nan")
    avg_to = float(np.mean(turnover))
    return {
        "cum_return": cum_ret, "ann_return": ann_ret, "ann_vol": ann_vol,
        "gross_sharpe": gross_sharpe, "sharpe": sharpe, "dsr_prob": dsr_p,
        "sortino": sortino, "max_drawdown": max_dd, "calmar": calmar,
        "win_rate": win_rate, "profit_factor": profit_factor,
        "avg_daily_turnover": avg_to, "ann_fee_drag": float(avg_to * tc * annualization_factor),
    }, equity


def compute_economic_backtest(
    actual_returns: np.ndarray,
    pred_returns: np.ndarray,
    direct_weights: np.ndarray | None = None,
    transaction_cost_bps: float = 15.0,
    annualization_factor: int = 252,
    q10_preds: np.ndarray | None = None,
    portfolio_cfg: dict[str, Any] | None = None,
    tc_grid_bps: list[float] | None = None,
    dsr_n_trials: int = 4,
) -> dict[str, Any]:
    cfg = portfolio_cfg or {}
    band = float(cfg.get("rebalance_band", 0.08))
    tail_q = float(cfg.get("tail_risk_quantile_cut", 0.10))
    tail_scale = float(cfg.get("tail_guard_scale", 0.45))

    r = np.asarray(actual_returns, dtype=float)
    r_hat = np.asarray(pred_returns, dtype=float)
    mask = np.isfinite(r) & np.isfinite(r_hat)
    r, r_hat = r[mask], r_hat[mask]
    q10_f = q10_preds[mask] if q10_preds is not None and len(q10_preds) == len(mask) else None

    if direct_weights is not None and len(direct_weights) == len(mask):
        w_raw = np.clip(np.asarray(direct_weights, dtype=float)[mask], 0.0, 1.0)
        pos_1step = _apply_rebalance_band(w_raw, band=band)
    else:
        pos_1step = np.where(r_hat > 0, 1.0, 0.0)

    pos_1step_tail = pos_1step.copy()
    if q10_f is not None:
        for t in range(len(pos_1step)):
            if t >= 20 and np.isfinite(q10_f[t]):
                hist_q10 = q10_f[max(0, t - 120):t]
                hist_q10 = hist_q10[np.isfinite(hist_q10)]
                if len(hist_q10) >= 15 and q10_f[t] < float(np.quantile(hist_q10, tail_q)):
                    pos_1step_tail[t] = pos_1step[t] * tail_scale
        pos_1step_tail = _apply_rebalance_band(pos_1step_tail, band=band)

    pos_2step = np.where(r_hat > 0, 1.0, 0.0)
    pos_bh = np.ones_like(r)

    m_1s, eq_1s = _eval_position_series(r, pos_1step, transaction_cost_bps, annualization_factor, dsr_n_trials)
    m_1t, eq_1t = _eval_position_series(r, pos_1step_tail, transaction_cost_bps, annualization_factor, dsr_n_trials)
    m_2s, eq_2s = _eval_position_series(r, pos_2step, transaction_cost_bps, annualization_factor, dsr_n_trials)
    m_bh, eq_bh = _eval_position_series(r, pos_bh, transaction_cost_bps, annualization_factor, 1)

    grid = tc_grid_bps or [0.0, 5.0, 10.0, 15.0, 25.0]
    tc_rows = []
    for bps in grid:
        a1, _ = _eval_position_series(r, pos_1step, bps, annualization_factor, dsr_n_trials)
        a2, _ = _eval_position_series(r, pos_1step_tail, bps, annualization_factor, dsr_n_trials)
        a3, _ = _eval_position_series(r, pos_2step, bps, annualization_factor, dsr_n_trials)
        a4, _ = _eval_position_series(r, pos_bh, bps, annualization_factor, 1)
        tc_rows.append({
            "tc_bps_per_side": float(bps),
            "sharpe_1step_netofcost": a1["sharpe"],
            "sharpe_1step_tailguard": a2["sharpe"],
            "sharpe_2step_raw": a3["sharpe"],
            "sharpe_buy_and_hold": a4["sharpe"],
            "ann_ret_1step": a1["ann_return"],
        })

    return {
        "one_step_netofcost": m_1s,
        "one_step_tail_guarded": m_1t,
        "two_step_raw": m_2s,
        "buy_and_hold": m_bh,
        "equity_1step": eq_1s,
        "equity_1step_tail": eq_1t,
        "equity_2step": eq_2s,
        "equity_buy_and_hold": eq_bh,
        "positions_1step": pos_1step,
        "positions_1step_tail": pos_1step_tail,
        "tc_sensitivity_table": pd.DataFrame(tc_rows),
    }


def evaluate_model_suite(
    y_true: np.ndarray, preds_by_model: dict[str, np.ndarray],
    y_prev: np.ndarray, y_train_mean: np.ndarray,
    primary_model: str = "ANN_Sliding_Full",
    dm_horizon: int = 1, ljung_box_lags: list[int] | None = None,
    mcs_reps: int = 800, mcs_block_len: int = 5,
) -> dict[str, Any]:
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
            cw = clark_west_test(y_true, y_hat, y_prim, h=dm_horizon) if name in nested_candidates else {"cw_stat": float("nan"), "cw_pvalue": float("nan")}
            pairwise_rows.append({
                "benchmark": name, "proposed": primary_model,
                "dm_mse_stat": dm_mse["dm_stat"], "dm_mse_pvalue": dm_mse["dm_pvalue"], "dm_mse_sig": significance_stars(dm_mse["dm_pvalue"]),
                "dm_mae_stat": dm_mae["dm_stat"], "dm_mae_pvalue": dm_mae["dm_pvalue"], "dm_mae_sig": significance_stars(dm_mae["dm_pvalue"]),
                "cw_stat": cw["cw_stat"], "cw_pvalue": cw["cw_pvalue"], "cw_sig": significance_stars(cw["cw_pvalue"]),
            })

    mcs_df = model_confidence_set(y_true, preds_by_model, loss="mse", n_bootstrap=mcs_reps, block_len=mcs_block_len)
    return {"metrics_table": pd.DataFrame(metrics_rows), "pairwise_tests": pd.DataFrame(pairwise_rows), "mcs_table": mcs_df}

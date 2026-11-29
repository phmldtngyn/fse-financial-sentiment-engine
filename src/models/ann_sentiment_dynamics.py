# -*- coding: utf-8 -*-
"""
src/models/ann_sentiment_dynamics.py (v4)
=========================================
Nâng cấp v4 tích hợp 3 đột phá từ các công trình 2025–2026:
1. **Volatility-Regime Gated Mixture** (MDPI Risks 2026; Guo & Hauptmann 2025):
   Cổng biến động (ret_20d_vol, range_ratio_20d) điều tiết động trọng số của nhánh mẫu hình
   cảm xúc 1 tuần tùy theo chế độ thị trường yên ắng hay biến động cao.
2. **1-Step End-to-End Net-of-Cost Portfolio Weight Head** (AFA / Journal of Finance 2025):
   Nhánh đầu ra tỷ trọng liên tục w_t in [0, 1] huấn luyện trên chuỗi thời gian liên tục
   bằng Differential Sharpe Loss có trừ thẳng chi phí giao dịch c * |w_t - w_{t-1}| và
   phạt quay vòng (w_t - w_{t-1})^2 — tự học né overtrade trong quá trình backprop.
3. **Conformalized Quantile Regression (CQR — Romano, Patterson & Candès, 2019)**:
   Hiệu chỉnh phần dư bất đồng nhất nhân quả trên tập validation cho [q10, q90] giúp
   tỷ lệ vi phạm VaR 10% bám sát mức danh nghĩa 10% và đạt chuẩn Kupiec POF.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# --------------------------------------------------------------------------- #
# 1. Data Auto-Discovery & Cross-Sectional Bank Group Loader
# --------------------------------------------------------------------------- #
def _find_col(columns: list[str], aliases: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def load_and_prepare_dataset(
    repo_root: Path,
    input_path: str | Path | None = None,
    sentiment_source: str = "gemini",
    candidate_paths: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    resolved_path: Path | None = None
    if input_path:
        p = Path(input_path)
        resolved_path = p if p.is_absolute() else (repo_root / p)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu đầu vào: {resolved_path}")
    else:
        for rel in (candidate_paths or [
            "s_t_daily_model_vs_gemini.csv",
            "data/processed/banking_with_sentiment_vietstock.parquet",
            "data/processed/banking_with_sentiment.parquet",
        ]):
            cand = repo_root / rel
            if cand.exists():
                resolved_path = cand
                break
        if resolved_path is None:
            raise FileNotFoundError("Không tìm thấy dữ liệu sentiment + ngân hàng trong repo.")

    raw = pd.read_parquet(resolved_path) if resolved_path.suffix.lower() == ".parquet" else pd.read_csv(resolved_path)
    raw.columns = [str(c).strip().lstrip("\ufeff") for c in raw.columns]
    cols = list(raw.columns)

    if "S_t_source" in cols:
        src_vals = raw["S_t_source"].astype(str).str.lower()
        if sentiment_source.lower() in set(src_vals):
            raw = raw[src_vals == sentiment_source.lower()].copy()

    date_col = _find_col(cols, ["trade_date", "date", "ngay"])
    if sentiment_source.lower() == "model":
        sent_col = _find_col(cols, ["S_model", "s_model", "S_t_model", "S_t", "Sentiment_NLP"])
    else:
        sent_col = _find_col(cols, ["S_t", "S_t_gemini", "Sentiment_NLP", "S_model"])
    ret_col = _find_col(cols, ["avg_return", "return", "ret"])
    liq_col = _find_col(cols, ["log_volume", "log_vol", "total_volume", "volume"])
    rng_col = _find_col(cols, ["avg_range", "intraday_range", "range"])

    if not (date_col and sent_col and ret_col and liq_col):
        raise ValueError(f"Thiếu cột bắt buộc trong {resolved_path.name}.")

    df = pd.DataFrame()
    df["trade_date"] = pd.to_datetime(raw[date_col], errors="coerce").dt.normalize()
    df["S_t"] = pd.to_numeric(raw[sent_col], errors="coerce")
    df["avg_return"] = pd.to_numeric(raw[ret_col], errors="coerce")
    liq_vals = pd.to_numeric(raw[liq_col], errors="coerce")
    df["log_volume"] = np.log1p(np.maximum(liq_vals, 0.0)) if liq_col.lower() in ("total_volume", "volume") else liq_vals
    if rng_col is not None:
        df["avg_range"] = pd.to_numeric(raw[rng_col], errors="coerce")

    df = df.dropna(subset=["trade_date"]).groupby("trade_date", as_index=False).mean(numeric_only=True)
    df = df.sort_values("trade_date").reset_index(drop=True)
    df = df.dropna(subset=["S_t", "avg_return", "log_volume"]).reset_index(drop=True)

    meta = {
        "source_file": str(resolved_path), "sentiment_source": sentiment_source,
        "sentiment_column_used": sent_col, "return_column_used": ret_col,
        "liquidity_column_used": liq_col, "has_avg_range": "avg_range" in df.columns,
        "n_rows": int(len(df)),
        "date_start": str(df["trade_date"].min().date()) if len(df) else "",
        "date_end": str(df["trade_date"].max().date()) if len(df) else "",
    }
    return df, meta


def load_bank_group_returns(
    repo_root: Path,
    state_banks: list[str] | None = None,
    candidate_files: list[str] | None = None,
) -> pd.DataFrame | None:
    state_set = set(b.upper() for b in (state_banks or ["VCB", "BID", "CTG"]))
    for rel in (candidate_files or ["data/processed/vietstock_price_daily.csv"]):
        p = repo_root / rel
        if not p.exists():
            continue
        try:
            raw = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
            raw.columns = [str(c).strip().lstrip("\ufeff") for c in raw.columns]
            cols = list(raw.columns)
            d_col = _find_col(cols, ["trade_date", "date", "ngay"])
            t_col = _find_col(cols, ["ticker", "symbol", "code", "ma_ck"])
            if not (d_col and t_col):
                continue
            r_col = _find_col(cols, ["return", "ret", "daily_return", "pct_change"])
            c_col = _find_col(cols, ["close", "adj_close", "close_price", "price"])
            if not (r_col or c_col):
                continue
            sub = raw[[d_col, t_col] + ([r_col] if r_col else [c_col])].copy()
            sub["trade_date"] = pd.to_datetime(sub[d_col], errors="coerce").dt.normalize()
            sub["ticker"] = sub[t_col].astype(str).str.upper().str.strip()
            sub = sub.dropna(subset=["trade_date", "ticker"]).sort_values(["ticker", "trade_date"])
            if r_col:
                sub["ret"] = pd.to_numeric(sub[r_col], errors="coerce")
            else:
                sub["px"] = pd.to_numeric(sub[c_col], errors="coerce")
                sub["ret"] = sub.groupby("ticker")["px"].pct_change()
            sub = sub.dropna(subset=["ret"])
            sub = sub[sub["ret"].abs() < 0.25]
            sub["group"] = np.where(sub["ticker"].isin(state_set), "state", "private")
            piv = sub.groupby(["trade_date", "group"])["ret"].mean().unstack("group").dropna()
            if "state" in piv.columns and "private" in piv.columns and len(piv) >= 100:
                out = piv.reset_index().rename(columns={"state": "ret_state", "private": "ret_private"})
                out["ret_spread"] = out["ret_private"] - out["ret_state"]
                return out
        except Exception:
            continue
    return None


# --------------------------------------------------------------------------- #
# 2. 1-Week Sentiment Pattern & 20D Regime Feature Engineering
# --------------------------------------------------------------------------- #
def classify_weekly_motif(s_window: np.ndarray, flat_threshold: float = 0.02) -> str:
    if len(s_window) < 3:
        return "Flat_Neutral"
    diffs = np.diff(s_window)
    net_change = float(s_window[-1] - s_window[0])
    vol = float(np.std(s_window))
    up_ratio = float(np.mean(diffs > flat_threshold))
    dn_ratio = float(np.mean(diffs < -flat_threshold))
    mid = len(s_window) // 2
    first_half = float(s_window[mid] - s_window[0])
    second_half = float(s_window[-1] - s_window[mid])

    if vol < flat_threshold and abs(net_change) < flat_threshold * 1.5:
        return "Flat_Neutral"
    if up_ratio >= 0.65 and net_change > flat_threshold:
        return "Persistent_Up"
    if dn_ratio >= 0.65 and net_change < -flat_threshold:
        return "Persistent_Down"
    if first_half < -flat_threshold and second_half > flat_threshold:
        return "V_Reversal_Up"
    if first_half > flat_threshold and second_half < -flat_threshold:
        return "Inverted_V_Fade"
    return "Choppy_Oscillation"


@dataclass
class FeatureDataset:
    dates: np.ndarray
    obs_dates: np.ndarray
    X_sent: np.ndarray
    X_mkt: np.ndarray
    X_mkt_only: np.ndarray
    regime_col_indices: list[int]     # Chỉ số cột biến động trong X_mkt cho Volatility-Regime Gate
    X_ar_dict: dict[str, np.ndarray]
    Y: np.ndarray
    Y_prev: np.ndarray
    realized_vol_20d: np.ndarray
    motifs: np.ndarray
    sent_feature_names: list[str]
    mkt_feature_names: list[str]
    mkt_only_feature_names: list[str]
    target_names: list[str]
    live_X_sent: np.ndarray
    live_X_mkt: np.ndarray
    live_obs_date: str
    live_motif: str
    live_prev_log_volume: float


def build_weekly_pattern_dataset(
    df: pd.DataFrame,
    pattern_window: int = 5,
    flat_threshold: float = 0.02,
    include_range: bool = True,
    regime_window: int = 20,
) -> FeatureDataset:
    W = max(3, int(pattern_window))
    R_WIN = max(W, int(regime_window))
    dates = df["trade_date"].to_numpy()
    S = df["S_t"].to_numpy(dtype=float)
    R = df["avg_return"].to_numpy(dtype=float)
    V = df["log_volume"].to_numpy(dtype=float)
    has_rng = include_range and ("avg_range" in df.columns)
    G = df["avg_range"].to_numpy(dtype=float) if has_rng else None
    dow = pd.to_datetime(df["trade_date"]).dt.dayofweek.to_numpy()

    sent_names = (
        [f"S_lag{k}" for k in range(W)]
        + [f"dS_lag{k}" for k in range(W - 1)]
        + [
            "S_week_net_change", "S_week_mean", "S_week_std",
            "S_week_up_ratio", "S_week_streak", "S_week_slope",
            "S_dev_20d", "abs_S_t",
            "motif_v_reversal_up", "motif_inverted_v_fade",
            "motif_persistent_up", "motif_persistent_down",
        ]
    )

    mkt_only_names = (
        [f"dliq_lag{k}" for k in range(W - 1)]
        + ["liq_shock_week", "liq_zscore_20d", "liq_week_slope"]
        + [f"ret_lag{k}" for k in range(W)]
        + ["ret_week_cum", "ret_20d_cum", "ret_20d_vol", "ret_week_pos_ratio"]
    )
    if has_rng:
        mkt_only_names += ["range_t", "range_ratio_20d"]
    mkt_only_names += ["dow_tue", "dow_wed", "dow_thu", "dow_fri"]

    reaction_names = [
        "react_S_x_liq_shock", "react_absS_x_liq_shock",
        "react_S_x_ret", "react_dS_x_dliq", "react_vrev_x_liq_z",
    ]
    mkt_names = mkt_only_names + reaction_names

    regime_col_indices = [i for i, nm in enumerate(mkt_names) if nm in ("ret_20d_vol", "range_ratio_20d", "liq_zscore_20d")]

    t_idx_x = np.arange(W, dtype=float)
    t_idx_c = t_idx_x - np.mean(t_idx_x)
    t_idx_denom = float(np.dot(t_idx_c, t_idx_c)) + 1e-12

    def _extract_row(t: int) -> tuple[list[float], list[float], list[float], str, float]:
        s_win, r_win, v_win = S[t - W + 1:t + 1], R[t - W + 1:t + 1], V[t - W + 1:t + 1]
        lo_reg = max(0, t - R_WIN + 1)
        s_reg, r_reg, v_reg = S[lo_reg:t + 1], R[lo_reg:t + 1], V[lo_reg:t + 1]

        s_lags = [float(S[t - k]) for k in range(W)]
        ds_win = np.diff(s_win)
        ds_lags = [float(ds_win[-1 - k]) for k in range(W - 1)]
        s_net, s_mean, s_std = float(s_win[-1] - s_win[0]), float(np.mean(s_win)), float(np.std(s_win))
        s_up_ratio = float(np.mean(ds_win > flat_threshold))
        streak = 0.0
        for d in ds_lags:
            if d > flat_threshold and streak >= 0:
                streak += 1.0
            elif d < -flat_threshold and streak <= 0:
                streak -= 1.0
            else:
                break
        s_slope = float(np.dot(t_idx_c, s_win - s_mean) / t_idx_denom)
        s_dev_20, abs_s_t = float(S[t] - np.mean(s_reg)), float(abs(S[t]))

        motif = classify_weekly_motif(s_win, flat_threshold=flat_threshold)
        m_vrev = 1.0 if motif == "V_Reversal_Up" else 0.0
        m_inv = 1.0 if motif == "Inverted_V_Fade" else 0.0
        m_pup = 1.0 if motif == "Persistent_Up" else 0.0
        m_pdn = 1.0 if motif == "Persistent_Down" else 0.0

        sent_vec = s_lags + ds_lags + [s_net, s_mean, s_std, s_up_ratio, streak, s_slope, s_dev_20, abs_s_t, m_vrev, m_inv, m_pup, m_pdn]

        dv_win = np.diff(v_win)
        dv_lags = [float(dv_win[-1 - k]) for k in range(W - 1)]
        v_mean = float(np.mean(v_win))
        v_shock = float(V[t] - v_mean)
        v_z20 = float((V[t] - np.mean(v_reg)) / (np.std(v_reg) + 1e-6))
        v_slope = float(np.dot(t_idx_c, v_win - v_mean) / t_idx_denom)

        r_lags = [float(R[t - k]) for k in range(W)]
        r_cum = float(np.prod(1.0 + r_win) - 1.0)
        r_cum20 = float(np.prod(1.0 + r_reg) - 1.0)
        r_vol20 = float(np.std(r_reg, ddof=1)) if len(r_reg) > 2 else float(np.std(r_reg))
        r_pos_ratio = float(np.mean(r_win > 0.0))

        mkt_only_vec = dv_lags + [v_shock, v_z20, v_slope] + r_lags + [r_cum, r_cum20, r_vol20, r_pos_ratio]
        if has_rng and G is not None:
            g_reg = G[lo_reg:t + 1]
            mkt_only_vec += [float(G[t]), float(G[t] / (np.mean(g_reg) + 1e-6))]
        dow_t = int(dow[t])
        mkt_only_vec += [1.0 if dow_t == d else 0.0 for d in (1, 2, 3, 4)]

        react_vec = [float(S[t] * v_shock), float(abs_s_t * v_shock), float(S[t] * R[t]), float(ds_lags[0] * dv_lags[0]), float(m_vrev * v_z20)]
        return sent_vec, mkt_only_vec + react_vec, mkt_only_vec, motif, r_vol20

    X_sent_list, X_mkt_list, X_mkt_only_list = [], [], []
    Y_list, Y_prev_list, d_pred, d_obs, motifs, rvols = [], [], [], [], [], []
    ar_lists: dict[str, list[list[float]]] = {"S_t": [], "avg_return": [], "log_volume": []}

    n = len(df)
    start_t = max(W - 1, 5)
    if n <= start_t + 20:
        raise ValueError(f"Chuỗi dữ liệu quá ngắn (n={n}) so với cửa sổ mẫu hình W={W}.")

    for t in range(start_t, n - 1):
        sv, mv, mov, motif, rvol20 = _extract_row(t)
        X_sent_list.append(sv)
        X_mkt_list.append(mv)
        X_mkt_only_list.append(mov)
        Y_list.append([S[t + 1], R[t + 1], V[t + 1]])
        Y_prev_list.append([S[t], R[t], V[t]])
        rvols.append(rvol20)
        d_pred.append(dates[t + 1])
        d_obs.append(dates[t])
        motifs.append(motif)

        dow_dummies = [1.0 if int(dow[t]) == d else 0.0 for d in (1, 2, 3, 4)]
        ar_lists["S_t"].append([1.0] + [float(S[t - k]) for k in range(W)] + dow_dummies)
        ar_lists["avg_return"].append([1.0] + [float(R[t - k]) for k in range(W)] + dow_dummies)
        ar_lists["log_volume"].append([1.0] + [float(V[t - k]) for k in range(W)] + dow_dummies)

    live_sv, live_mv, _, live_motif, _ = _extract_row(n - 1)
    return FeatureDataset(
        dates=np.array(d_pred), obs_dates=np.array(d_obs),
        X_sent=np.array(X_sent_list, dtype=float), X_mkt=np.array(X_mkt_list, dtype=float),
        X_mkt_only=np.array(X_mkt_only_list, dtype=float),
        regime_col_indices=regime_col_indices,
        X_ar_dict={k: np.array(v, dtype=float) for k, v in ar_lists.items()},
        Y=np.array(Y_list, dtype=float), Y_prev=np.array(Y_prev_list, dtype=float),
        realized_vol_20d=np.array(rvols, dtype=float), motifs=np.array(motifs),
        sent_feature_names=sent_names, mkt_feature_names=mkt_names,
        mkt_only_feature_names=mkt_only_names, target_names=["S_t", "avg_return", "log_volume"],
        live_X_sent=np.array(live_sv, dtype=float).reshape(1, -1),
        live_X_mkt=np.array(live_mv, dtype=float).reshape(1, -1),
        live_obs_date=str(pd.to_datetime(dates[-1]).date()),
        live_motif=live_motif, live_prev_log_volume=float(V[-1]),
    )


# --------------------------------------------------------------------------- #
# 3. Causal Scaler, Baselines, Recency, Shrinkage & CQR Conformal Calibration
# --------------------------------------------------------------------------- #
class CausalScaler:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "CausalScaler":
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return np.clip((X - self.mean_) / self.std_, -6.0, 6.0)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return X_scaled * self.std_ + self.mean_


def ridge_fit_predict(X_train: np.ndarray, Y_train: np.ndarray, X_test: np.ndarray, alpha: float = 40.0) -> np.ndarray:
    sc_x = CausalScaler().fit(X_train)
    sc_y = CausalScaler().fit(Y_train)
    Xtr = sc_x.transform(X_train)
    Ytr = sc_y.transform(Y_train)
    W = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    return sc_y.inverse_transform(sc_x.transform(X_test) @ W)


def _recency_weights(n: int, half_life: float) -> np.ndarray:
    if half_life <= 0 or n <= 1:
        return np.ones(n, dtype=float)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w = np.exp(-np.log(2.0) * age / half_life)
    return w * (n / np.sum(w))


def _fit_val_shrinkage(y_val_true: np.ndarray, y_val_pred: np.ndarray, y_tr_mean: np.ndarray) -> np.ndarray:
    out_dim = y_val_true.shape[1]
    lambdas = np.ones(out_dim, dtype=float)
    for j in range(out_dim):
        yt_c, yp_c = y_val_true[:, j] - y_tr_mean[j], y_val_pred[:, j] - y_tr_mean[j]
        denom = float(np.dot(yp_c, yp_c))
        lambdas[j] = float(np.clip(np.dot(yp_c, yt_c) / denom, 0.05, 1.0)) if denom > 1e-12 else 0.25
    return lambdas


def _fit_cqr_offsets(y_val_ret: np.ndarray, q_val_pred: np.ndarray, alpha_tail: float = 0.10) -> tuple[float, float]:
    """
    Conformalized Quantile Regression (Romano, Patterson & Candès, 2019) một phía nhân quả:
    - Tính độ lệch bất đồng nhất e_lo = q10_hat - y_val và e_hi = y_val - q90_hat trên tập validation.
    - Chọn mức phân vị hiệu chỉnh mẫu nhỏ k = ceil((n_val + 1) * (1 - alpha_tail)) / n_val.
    """
    n_val = len(y_val_ret)
    if n_val < 10:
        return 0.0, 0.0
    level = min(math.ceil((n_val + 1) * (1.0 - alpha_tail)) / n_val, 1.0)
    e_lo = q_val_pred[:, 0] - y_val_ret
    e_hi = y_val_ret - q_val_pred[:, 2]
    d_lo = float(np.quantile(e_lo, level))
    d_hi = float(np.quantile(e_hi, level))
    return d_lo, d_hi


# --------------------------------------------------------------------------- #
# 4A. PyTorch v4: Volatility-Regime Gated + Residual-AR + Quantile + 1-Step Net-of-Cost Head
# --------------------------------------------------------------------------- #
if HAS_TORCH:
    class _TorchRegimeGatedNetOfCostNet(nn.Module):
        def __init__(
            self,
            sent_dim: int, mkt_dim: int, out_dim: int,
            regime_col_indices: list[int],
            pattern_latent_dim: int = 8, market_latent_dim: int = 12,
            hidden_dims: list[int] | None = None, dropout: float = 0.30,
            use_sent_branch: bool = True,
        ) -> None:
            super().__init__()
            self.use_sent_branch = use_sent_branch and (sent_dim > 0)
            self.regime_col_indices = regime_col_indices if regime_col_indices else [0]
            h_dims = hidden_dims or [24, 12]
            raw_dim = (sent_dim + mkt_dim) if self.use_sent_branch else mkt_dim

            self.linear_skip = nn.Linear(raw_dim, out_dim)

            if self.use_sent_branch:
                self.sent_encoder = nn.Sequential(
                    nn.Linear(sent_dim, pattern_latent_dim * 2),
                    nn.LayerNorm(pattern_latent_dim * 2),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(pattern_latent_dim * 2, pattern_latent_dim),
                    nn.SiLU(),
                )
                # Volatility-Regime Gate (MDPI Risks 2026): điều tiết sức mạnh nhánh cảm xúc theo chế độ biến động
                self.regime_gate = nn.Sequential(
                    nn.Linear(len(self.regime_col_indices), pattern_latent_dim),
                    nn.Sigmoid(),
                )
            else:
                self.sent_encoder = None
                self.regime_gate = None

            self.mkt_encoder = nn.Sequential(
                nn.Linear(mkt_dim, market_latent_dim),
                nn.LayerNorm(market_latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )

            if self.use_sent_branch:
                self.mkt_to_gate = nn.Linear(market_latent_dim, pattern_latent_dim)
                fused_dim = pattern_latent_dim * 2 + market_latent_dim
            else:
                self.mkt_to_gate = None
                fused_dim = market_latent_dim

            # 3 Decoupled point heads
            self.task_heads = nn.ModuleList()
            for _ in range(out_dim):
                layers: list[nn.Module] = []
                in_d = fused_dim
                for hd in h_dims:
                    layers.extend([nn.Linear(in_d, hd), nn.LayerNorm(hd), nn.SiLU(), nn.Dropout(dropout)])
                    in_d = hd
                layers.append(nn.Linear(in_d, 1))
                self.task_heads.append(nn.Sequential(*layers))

            # Non-Crossing Quantile Tail-Risk Head (q10, q50, q90)
            self.quantile_head = nn.Sequential(
                nn.Linear(fused_dim, 16), nn.LayerNorm(16), nn.SiLU(), nn.Dropout(dropout), nn.Linear(16, 3),
            )

            # 1-Step End-to-End Net-of-Cost Portfolio Weight Head (AFA / JoF 2025)
            # Nhận [fused.detach(), point_ret_hat.detach()] -> xuất tỷ trọng liên tục w_t in [0, 1]
            self.portfolio_head = nn.Sequential(
                nn.Linear(fused_dim + 1, 16),
                nn.LayerNorm(16),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(16, 1),
            )
            # Khởi tạo bias dương nhẹ (+0.5) cho long-only equity bias (tránh bắt đầu ở trạng thái cash 0)
            nn.init.constant_(self.portfolio_head[-1].bias, 0.5)
            self.alpha_res = nn.Parameter(torch.full((out_dim,), 0.25))

        def forward(self, x_sent: torch.Tensor, x_mkt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            raw = torch.cat([x_sent, x_mkt], dim=-1) if self.use_sent_branch else x_mkt
            lin_out = self.linear_skip(raw)

            z_mkt = self.mkt_encoder(x_mkt)
            if self.use_sent_branch and self.sent_encoder is not None and self.mkt_to_gate is not None and self.regime_gate is not None:
                z_sent = self.sent_encoder(x_sent)
                x_reg = x_mkt[:, self.regime_col_indices]
                g_reg = self.regime_gate(x_reg)
                z_sent_reg = z_sent * (0.5 + g_reg)
                gate = torch.sigmoid(self.mkt_to_gate(z_mkt))
                z_react = z_sent_reg * gate
                fused = torch.cat([z_sent_reg, z_mkt, z_react], dim=-1)
            else:
                fused = z_mkt

            nl_out = torch.cat([head(fused) for head in self.task_heads], dim=-1)
            point_out = lin_out + self.alpha_res * nl_out

            q_raw = self.quantile_head(fused)
            q50 = q_raw[:, 0:1]
            sp_dn = nn.functional.softplus(q_raw[:, 1:2]) + 0.05
            sp_up = nn.functional.softplus(q_raw[:, 2:3]) + 0.05
            q_out = torch.cat([q50 - sp_dn, q50, q50 + sp_up], dim=-1)

            # Portfolio head tách gradient để không làm nhiễu point-forecast heads
            p_in = torch.cat([fused.detach(), point_out[:, 1:2].detach()], dim=-1)
            w_out = torch.sigmoid(self.portfolio_head(p_in)).squeeze(-1)
            return point_out, q_out, w_out


class TorchANNRegressor:
    """Wrapper PyTorch v4: Point (Huber) + CQR Quantiles (Pinball) + 1-Step Net-of-Cost Portfolio Head."""

    def __init__(
        self,
        sent_dim: int, mkt_dim: int, out_dim: int,
        regime_col_indices: list[int],
        pattern_latent_dim: int = 8, market_latent_dim: int = 12,
        hidden_dims: list[int] | None = None, dropout: float = 0.30,
        lr: float = 1.5e-3, weight_decay: float = 5e-3,
        batch_size: int = 32, patience: int = 14, grad_clip_norm: float = 1.0,
        loss_type: str = "huber", huber_delta: float = 1.0,
        loss_weights: list[float] | None = None,
        quantiles: list[float] | None = None, quantile_loss_weight: float = 0.65,
        conformal_cqr: bool = True,
        portfolio_loss_weight: float = 0.35, portfolio_tc_bps: float = 15.0,
        portfolio_turnover_penalty: float = 2.5,
        use_sent_branch: bool = True, val_shrinkage: bool = True, seed: int = 42,
    ) -> None:
        self.sent_dim = sent_dim
        self.mkt_dim = mkt_dim
        self.out_dim = out_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.loss_type = loss_type
        self.huber_delta = huber_delta
        self.quantile_loss_weight = quantile_loss_weight
        self.conformal_cqr = conformal_cqr
        self.portfolio_loss_weight = portfolio_loss_weight
        self.portfolio_tc = portfolio_tc_bps / 10000.0
        self.portfolio_to_pen = portfolio_turnover_penalty
        self.use_sent_branch = use_sent_branch
        self.val_shrinkage = val_shrinkage
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.net = _TorchRegimeGatedNetOfCostNet(
            sent_dim=sent_dim, mkt_dim=mkt_dim, out_dim=out_dim,
            regime_col_indices=regime_col_indices,
            pattern_latent_dim=pattern_latent_dim, market_latent_dim=market_latent_dim,
            hidden_dims=hidden_dims, dropout=dropout, use_sent_branch=use_sent_branch,
        ).to(self.device)

        self.loss_weights = torch.tensor(loss_weights or [1.0] * out_dim, dtype=torch.float32, device=self.device)
        self.quantiles_t = torch.tensor(quantiles or [0.10, 0.50, 0.90], dtype=torch.float32, device=self.device)
        self.sc_sent = CausalScaler()
        self.sc_mkt = CausalScaler()
        self.sc_y = CausalScaler()
        self.shrinkage_ = np.ones(out_dim, dtype=float)
        self.tr_mean_ = np.zeros(out_dim, dtype=float)
        self.cqr_d_lo_ = 0.0
        self.cqr_d_hi_ = 0.0

    def _forecast_loss(self, pred: torch.Tensor, q_pred: torch.Tensor, target: torch.Tensor, sample_w: torch.Tensor | None = None) -> torch.Tensor:
        err = nn.functional.huber_loss(pred, target, reduction="none", delta=self.huber_delta) if self.loss_type == "huber" else ((pred - target) ** 2)
        weighted = err * self.loss_weights
        p_loss = torch.mean(weighted * sample_w.unsqueeze(1)) if sample_w is not None else torch.mean(weighted)
        diff = target[:, 1:2] - q_pred
        pb = torch.maximum(self.quantiles_t * diff, (self.quantiles_t - 1.0) * diff)
        q_loss = torch.mean(pb * sample_w.unsqueeze(1)) if sample_w is not None else torch.mean(pb)
        return p_loss + self.quantile_loss_weight * q_loss

    def _portfolio_loss(self, w_seq: torch.Tensor, r_raw_seq: torch.Tensor) -> torch.Tensor:
        """Chronological Net-of-Cost Differential Sharpe + Turnover-Smoothed Loss (AFA / JoF 2025)."""
        dw = torch.cat([torch.zeros(1, device=w_seq.device), w_seq[1:] - w_seq[:-1]])
        net_r = w_seq * r_raw_seq - self.portfolio_tc * torch.abs(dw)
        mean_r = torch.mean(net_r)
        std_r = torch.sqrt(torch.var(net_r, unbiased=False) + 1e-6)
        neg_sharpe = -(mean_r / std_r)
        smooth_pen = self.portfolio_to_pen * torch.mean(dw ** 2)
        return neg_sharpe + smooth_pen

    def fit(
        self,
        X_sent_tr: np.ndarray, X_mkt_tr: np.ndarray, Y_tr: np.ndarray,
        X_sent_val: np.ndarray, X_mkt_val: np.ndarray, Y_val: np.ndarray,
        epochs: int = 90, recency_half_life: float = 180.0,
    ) -> dict[str, float]:
        self.sc_sent.fit(X_sent_tr)
        self.sc_mkt.fit(X_mkt_tr)
        self.sc_y.fit(Y_tr)
        self.tr_mean_ = np.mean(Y_tr, axis=0)

        xs_tr = torch.tensor(self.sc_sent.transform(X_sent_tr), dtype=torch.float32, device=self.device)
        xm_tr = torch.tensor(self.sc_mkt.transform(X_mkt_tr), dtype=torch.float32, device=self.device)
        y_tr = torch.tensor(self.sc_y.transform(Y_tr), dtype=torch.float32, device=self.device)
        r_raw_tr = torch.tensor(Y_tr[:, 1], dtype=torch.float32, device=self.device)
        sw_tr = torch.tensor(_recency_weights(len(Y_tr), recency_half_life), dtype=torch.float32, device=self.device)

        xs_va = torch.tensor(self.sc_sent.transform(X_sent_val), dtype=torch.float32, device=self.device)
        xm_va = torch.tensor(self.sc_mkt.transform(X_mkt_val), dtype=torch.float32, device=self.device)
        y_va = torch.tensor(self.sc_y.transform(Y_val), dtype=torch.float32, device=self.device)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 10), eta_min=self.lr * 0.1)

        best_val, best_state, best_epoch, no_improve = float("inf"), None, 0, 0
        n_tr = len(xs_tr)
        rng = np.random.default_rng(self.seed)

        for ep in range(1, epochs + 1):
            self.net.train()
            idx = rng.permutation(n_tr)
            for start in range(0, n_tr, self.batch_size):
                b = idx[start:start + self.batch_size]
                opt.zero_grad()
                pred, q_pred, _ = self.net(xs_tr[b], xm_tr[b])
                loss = self._forecast_loss(pred, q_pred, y_tr[b], sw_tr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip_norm)
                opt.step()

            # Chronological full-window pass cho 1-Step Net-of-Cost Portfolio Head
            if self.portfolio_loss_weight > 0 and self.use_sent_branch:
                opt.zero_grad()
                _, _, w_seq = self.net(xs_tr, xm_tr)
                p_loss = self.portfolio_loss_weight * self._portfolio_loss(w_seq, r_raw_tr)
                p_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.portfolio_head.parameters(), self.grad_clip_norm)
                opt.step()

            sched.step()
            self.net.eval()
            with torch.no_grad():
                vp, vq, _ = self.net(xs_va, xm_va)
                v_loss = float(self._forecast_loss(vp, vq, y_va).item())

            if v_loss < best_val - 1e-6:
                best_val, best_epoch, no_improve = v_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        self.net.eval()
        with torch.no_grad():
            tp, tq, _ = self.net(xs_tr, xm_tr)
            tr_loss = float(self._forecast_loss(tp, tq, y_tr).item())
            vp, vq, _ = self.net(xs_va, xm_va)
            va_raw = self.sc_y.inverse_transform(vp.cpu().numpy())
            q_va_np = vq.cpu().numpy() * self.sc_y.std_[1] + self.sc_y.mean_[1]

        self.shrinkage_ = _fit_val_shrinkage(Y_val, va_raw, self.tr_mean_) if self.val_shrinkage else np.ones(self.out_dim)
        if self.conformal_cqr:
            self.cqr_d_lo_, self.cqr_d_hi_ = _fit_cqr_offsets(Y_val[:, 1], q_va_np, alpha_tail=0.10)
        else:
            self.cqr_d_lo_, self.cqr_d_hi_ = 0.0, 0.0
        return {"train_loss": tr_loss, "val_loss": best_val, "best_epoch": float(best_epoch)}

    def predict(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.net.eval()
        xs = torch.tensor(self.sc_sent.transform(X_sent), dtype=torch.float32, device=self.device)
        xm = torch.tensor(self.sc_mkt.transform(X_mkt), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            p_s, q_s, w_s = self.net(xs, xm)
            raw = self.sc_y.inverse_transform(p_s.cpu().numpy())
            q_np = q_s.cpu().numpy() * self.sc_y.std_[1] + self.sc_y.mean_[1]
            w_np = w_s.cpu().numpy()
        p_cal = self.tr_mean_ + self.shrinkage_ * (raw - self.tr_mean_)
        if self.conformal_cqr:
            q_cal = q_np.copy()
            q_cal[:, 0] = np.minimum(q_np[:, 0] - self.cqr_d_lo_, q_np[:, 1])
            q_cal[:, 2] = np.maximum(q_np[:, 2] + self.cqr_d_hi_, q_np[:, 1])
            q_np = q_cal
        return p_cal, q_np, w_np

    def input_sensitivities(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        xs = torch.tensor(self.sc_sent.transform(X_sent), dtype=torch.float32, device=self.device, requires_grad=True)
        xm = torch.tensor(self.sc_mkt.transform(X_mkt), dtype=torch.float32, device=self.device, requires_grad=True)
        out, _, _ = self.net(xs, xm)
        signed_list, abs_list = [], []
        for j in range(self.out_dim):
            self.net.zero_grad()
            if xs.grad is not None:
                xs.grad.zero_()
            if xm.grad is not None:
                xm.grad.zero_()
            out[:, j].sum().backward(retain_graph=(j < self.out_dim - 1))
            gs = xs.grad.detach().cpu().numpy() if xs.grad is not None else np.zeros((len(X_sent), self.sent_dim))
            gm = xm.grad.detach().cpu().numpy() if xm.grad is not None else np.zeros((len(X_mkt), self.mkt_dim))
            g_all = np.concatenate([gs, gm], axis=1)
            signed_list.append(np.mean(g_all, axis=0))
            abs_list.append(np.mean(np.abs(g_all), axis=0))
        return np.array(signed_list), np.array(abs_list)


# --------------------------------------------------------------------------- #
# 4B. Pure-NumPy Fallback v4 (Point + CQR Quantiles + Smooth Direct Weight)
# --------------------------------------------------------------------------- #
class NumpyANNRegressor:
    def __init__(
        self,
        sent_dim: int, mkt_dim: int, out_dim: int,
        hidden_dims: list[int] | None = None, lr: float = 3e-3, weight_decay: float = 5e-3,
        batch_size: int = 32, patience: int = 14, huber_delta: float = 1.0,
        loss_weights: list[float] | None = None, quantiles: list[float] | None = None,
        conformal_cqr: bool = True, use_sent_branch: bool = True, val_shrinkage: bool = True, seed: int = 42,
    ) -> None:
        self.sent_dim, self.mkt_dim, self.out_dim = sent_dim, mkt_dim, out_dim
        self.use_sent_branch = use_sent_branch and (sent_dim > 0)
        self.in_dim = (sent_dim + mkt_dim) if self.use_sent_branch else mkt_dim
        self.h_dims = hidden_dims or [24, 12]
        self.lr, self.weight_decay, self.batch_size, self.patience = lr, weight_decay, batch_size, patience
        self.huber_delta = huber_delta
        self.loss_weights = np.array(loss_weights or [1.0] * out_dim, dtype=float)
        self.quantiles = quantiles or [0.10, 0.50, 0.90]
        self.conformal_cqr, self.val_shrinkage, self.seed = conformal_cqr, val_shrinkage, seed

        rng = np.random.default_rng(seed)
        dims = [self.in_dim, *self.h_dims, out_dim]
        self.weights = [rng.normal(0.0, np.sqrt(1.5 / (dims[i] + dims[i + 1])), size=(dims[i], dims[i + 1])) for i in range(len(dims) - 1)]
        self.biases = [np.zeros((1, dims[i + 1]), dtype=float) for i in range(len(dims) - 1)]
        self.W_skip = rng.normal(0.0, 0.05, size=(self.in_dim, out_dim))
        self.sc_sent, self.sc_mkt, self.sc_y = CausalScaler(), CausalScaler(), CausalScaler()
        self.shrinkage_, self.tr_mean_ = np.ones(out_dim, dtype=float), np.zeros(out_dim, dtype=float)
        self.resid_q_offsets_ = np.array([-0.015, 0.0, 0.015], dtype=float)

    def _concat(self, X_sent: np.ndarray, X_mkt: np.ndarray, fit_scalers: bool = False) -> np.ndarray:
        if fit_scalers:
            self.sc_sent.fit(X_sent)
            self.sc_mkt.fit(X_mkt)
        xm = self.sc_mkt.transform(X_mkt)
        return np.concatenate([self.sc_sent.transform(X_sent), xm], axis=1) if self.use_sent_branch else xm

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        acts, zs, a = [X], [], X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            zs.append(z)
            a = np.tanh(z) if i < len(self.weights) - 1 else z
            acts.append(a)
        return acts, zs, X @ self.W_skip + 0.35 * acts[-1]

    def _huber_loss(self, pred: np.ndarray, target: np.ndarray) -> float:
        diff = np.abs(pred - target)
        d = self.huber_delta
        return float(np.mean(np.where(diff <= d, 0.5 * (diff ** 2), d * (diff - 0.5 * d)) * self.loss_weights))

    def fit(
        self, X_sent_tr: np.ndarray, X_mkt_tr: np.ndarray, Y_tr: np.ndarray,
        X_sent_val: np.ndarray, X_mkt_val: np.ndarray, Y_val: np.ndarray,
        epochs: int = 90, recency_half_life: float = 180.0,
    ) -> dict[str, float]:
        Xtr = self._concat(X_sent_tr, X_mkt_tr, fit_scalers=True)
        self.sc_y.fit(Y_tr)
        self.tr_mean_ = np.mean(Y_tr, axis=0)
        Ytr = self.sc_y.transform(Y_tr)
        sw = _recency_weights(len(Y_tr), recency_half_life)
        Xva, Yva = self._concat(X_sent_val, X_mkt_val, fit_scalers=False), self.sc_y.transform(Y_val)

        mW, vW = [np.zeros_like(w) for w in self.weights], [np.zeros_like(w) for w in self.weights]
        mb, vb = [np.zeros_like(b) for b in self.biases], [np.zeros_like(b) for b in self.biases]
        mWs, vWs = np.zeros_like(self.W_skip), np.zeros_like(self.W_skip)
        t_step, beta1, beta2, eps = 0, 0.9, 0.999, 1e-8
        best_val, best_params, best_epoch, no_improve = float("inf"), None, 0, 0
        rng = np.random.default_rng(self.seed)

        for ep in range(1, epochs + 1):
            idx = rng.permutation(len(Xtr))
            for start in range(0, len(Xtr), self.batch_size):
                b = idx[start:start + self.batch_size]
                xb, yb, swb = Xtr[b], Ytr[b], sw[b][:, None]
                acts, zs, pred = self._forward(xb)
                d_out = (np.clip(pred - yb, -self.huber_delta, self.huber_delta) * self.loss_weights * swb) / (len(xb) * self.out_dim)
                t_step += 1
                gWs = xb.T @ d_out + self.weight_decay * self.W_skip
                mWs, vWs = beta1 * mWs + (1.0 - beta1) * gWs, beta2 * vWs + (1.0 - beta2) * (gWs ** 2)
                self.W_skip -= self.lr * (mWs / (1.0 - beta1 ** t_step)) / (np.sqrt(vWs / (1.0 - beta2 ** t_step)) + eps)
                delta = 0.35 * d_out
                for layer in range(len(self.weights) - 1, -1, -1):
                    gW = acts[layer].T @ delta + self.weight_decay * self.weights[layer]
                    gb = np.sum(delta, axis=0, keepdims=True)
                    if layer > 0:
                        delta = (delta @ self.weights[layer].T) * (1.0 - np.tanh(zs[layer - 1]) ** 2)
                    mW[layer], vW[layer] = beta1 * mW[layer] + (1.0 - beta1) * gW, beta2 * vW[layer] + (1.0 - beta2) * (gW ** 2)
                    self.weights[layer] -= self.lr * (mW[layer] / (1.0 - beta1 ** t_step)) / (np.sqrt(vW[layer] / (1.0 - beta2 ** t_step)) + eps)
                    mb[layer], vb[layer] = beta1 * mb[layer] + (1.0 - beta1) * gb, beta2 * vb[layer] + (1.0 - beta2) * (gb ** 2)
                    self.biases[layer] -= self.lr * (mb[layer] / (1.0 - beta1 ** t_step)) / (np.sqrt(vb[layer] / (1.0 - beta2 ** t_step)) + eps)

            v_loss = self._huber_loss(self._forward(Xva)[2], Yva)
            if v_loss < best_val - 1e-6:
                best_val, best_epoch, no_improve = v_loss, ep, 0
                best_params = ([w.copy() for w in self.weights], [b.copy() for b in self.biases], self.W_skip.copy())
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_params is not None:
            self.weights, self.biases, self.W_skip = best_params
        tr_loss = self._huber_loss(self._forward(Xtr)[2], Ytr)
        va_raw = self.sc_y.inverse_transform(self._forward(Xva)[2])
        self.shrinkage_ = _fit_val_shrinkage(Y_val, va_raw, self.tr_mean_) if self.val_shrinkage else np.ones(self.out_dim)
        va_cal = self.tr_mean_ + self.shrinkage_ * (va_raw - self.tr_mean_)
        self.resid_q_offsets_ = np.quantile(Y_val[:, 1] - va_cal[:, 1], self.quantiles)
        return {"train_loss": tr_loss, "val_loss": best_val, "best_epoch": float(best_epoch)}

    def predict(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = self._concat(X_sent, X_mkt, fit_scalers=False)
        raw = self.sc_y.inverse_transform(self._forward(X)[2])
        p_cal = self.tr_mean_ + self.shrinkage_ * (raw - self.tr_mean_)
        q_out = p_cal[:, 1:2] + self.resid_q_offsets_[None, :]
        # Smooth sigmoid weight fallback
        w_out = 1.0 / (1.0 + np.exp(-np.clip(p_cal[:, 1] / (self.sc_y.std_[1] * 0.25 + 1e-6), -6.0, 6.0)))
        return p_cal, q_out, w_out

    def input_sensitivities(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self._concat(X_sent, X_mkt, fit_scalers=False)
        acts, zs, _ = self._forward(X)
        signed_list, abs_list = [], []
        for j in range(self.out_dim):
            delta = np.zeros_like(acts[-1])
            delta[:, j] = 0.35
            for layer in range(len(self.weights) - 1, -1, -1):
                delta = delta @ self.weights[layer].T
                if layer > 0:
                    delta = delta * (1.0 - np.tanh(zs[layer - 1]) ** 2)
            grad = delta + self.W_skip[:, j][None, :]
            if not self.use_sent_branch:
                grad = np.concatenate([np.zeros((len(X), self.sent_dim)), grad], axis=1)
            signed_list.append(np.mean(grad, axis=0))
            abs_list.append(np.mean(np.abs(grad), axis=0))
        return np.array(signed_list), np.array(abs_list)


# --------------------------------------------------------------------------- #
# 5. Sliding-Window Walk-Forward Engine v4
# --------------------------------------------------------------------------- #
@dataclass
class SlidingWindowConfig:
    window_mode: str = "sliding"
    train_window: int = 500
    val_ratio: float = 0.15
    step_size: int = 15
    test_size: int = 400
    recency_half_life: float = 180.0
    warm_start: bool = True
    backend: str = "auto"
    pattern_latent_dim: int = 8
    market_latent_dim: int = 12
    hidden_dims: list[int] = field(default_factory=lambda: [24, 12])
    dropout: float = 0.30
    learning_rate: float = 1.5e-3
    weight_decay: float = 5e-3
    loss_type: str = "huber"
    huber_delta: float = 1.0
    n_ensemble: int = 3
    predict_liquidity_delta: bool = True
    val_shrinkage_calibration: bool = True
    quantiles: list[float] = field(default_factory=lambda: [0.10, 0.50, 0.90])
    quantile_loss_weight: float = 0.65
    conformal_cqr: bool = True
    portfolio_loss_weight: float = 0.35
    portfolio_tc_bps: float = 15.0
    portfolio_turnover_penalty: float = 2.5
    epochs: int = 90
    warm_start_epochs: int = 35
    batch_size: int = 32
    early_stopping_patience: int = 14
    grad_clip_norm: float = 1.0
    loss_weights: list[float] = field(default_factory=lambda: [1.0, 1.8, 1.0])
    seed: int = 42


def _create_ann(
    sent_dim: int, mkt_dim: int, out_dim: int, regime_col_indices: list[int],
    cfg: SlidingWindowConfig, use_sent_branch: bool = True, seed_offset: int = 0,
) -> TorchANNRegressor | NumpyANNRegressor:
    use_torch = (cfg.backend == "torch") or (cfg.backend == "auto" and HAS_TORCH)
    if use_torch and HAS_TORCH:
        return TorchANNRegressor(
            sent_dim=sent_dim, mkt_dim=mkt_dim, out_dim=out_dim, regime_col_indices=regime_col_indices,
            pattern_latent_dim=cfg.pattern_latent_dim, market_latent_dim=cfg.market_latent_dim,
            hidden_dims=cfg.hidden_dims, dropout=cfg.dropout, lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay, batch_size=cfg.batch_size, patience=cfg.early_stopping_patience,
            grad_clip_norm=cfg.grad_clip_norm, loss_type=cfg.loss_type, huber_delta=cfg.huber_delta,
            loss_weights=cfg.loss_weights, quantiles=cfg.quantiles, quantile_loss_weight=cfg.quantile_loss_weight,
            conformal_cqr=cfg.conformal_cqr, portfolio_loss_weight=cfg.portfolio_loss_weight,
            portfolio_tc_bps=cfg.portfolio_tc_bps, portfolio_turnover_penalty=cfg.portfolio_turnover_penalty,
            use_sent_branch=use_sent_branch, val_shrinkage=cfg.val_shrinkage_calibration,
            seed=cfg.seed + seed_offset * 17,
        )
    return NumpyANNRegressor(
        sent_dim=sent_dim, mkt_dim=mkt_dim, out_dim=out_dim, hidden_dims=cfg.hidden_dims,
        lr=max(cfg.learning_rate * 2.0, 1e-3), weight_decay=cfg.weight_decay, batch_size=cfg.batch_size,
        patience=cfg.early_stopping_patience, huber_delta=cfg.huber_delta, loss_weights=cfg.loss_weights,
        quantiles=cfg.quantiles, conformal_cqr=cfg.conformal_cqr, use_sent_branch=use_sent_branch,
        val_shrinkage=cfg.val_shrinkage_calibration, seed=cfg.seed + seed_offset * 17,
    )


def run_sliding_window_experiment(
    dataset: FeatureDataset,
    cfg: SlidingWindowConfig,
    verbose: bool = True,
) -> dict[str, Any]:
    n = len(dataset.Y)
    min_train = max(80, min(cfg.train_window, n - 30))
    test_size = min(cfg.test_size, max(20, n - min_train))
    test_start = n - test_size
    if test_start < 60:
        raise ValueError(f"Không đủ dữ liệu train ({test_start}) trước tập test ({test_size}).")

    backend_used = "torch" if ((cfg.backend == "torch" or cfg.backend == "auto") and HAS_TORCH) else "numpy"
    n_ens = max(1, int(cfg.n_ensemble))
    if verbose:
        print(
            f"[ANN-Dynamics v4] Backend={backend_used} | Mode={cfg.window_mode} | "
            f"TrainWin={cfg.train_window} | Step={cfg.step_size} | Ens={n_ens} | "
            f"CQR={cfg.conformal_cqr} | 1StepTC={cfg.portfolio_tc_bps:.0f}bps | OOS={test_size} (N={n})"
        )

    Y_model = dataset.Y.copy()
    if cfg.predict_liquidity_delta:
        Y_model[:, 2] = dataset.Y[:, 2] - dataset.Y_prev[:, 2]

    out_dim = dataset.Y.shape[1]
    model_names = [
        "ANN_Sliding_Full", "ANN_No_Sentiment_Pattern", "Ridge_Multivariate",
        "AR_Lag5", "Naive_RW", "Historical_Mean",
    ]
    preds = {m: np.full((test_size, out_dim), np.nan, dtype=float) for m in model_names}
    train_means = np.full((test_size, out_dim), np.nan, dtype=float)
    q_preds_ann = np.full((test_size, len(cfg.quantiles)), np.nan, dtype=float)
    q_preds_emp = np.full((test_size, len(cfg.quantiles)), np.nan, dtype=float)
    direct_weights_oos = np.full(test_size, np.nan, dtype=float)
    window_logs: list[dict[str, Any]] = []
    signed_sens_list, abs_sens_list = [], []

    ann_full_ens: list[TorchANNRegressor | NumpyANNRegressor] = []
    ann_nosent: TorchANNRegressor | NumpyANNRegressor | None = None

    for offset in range(0, test_size, cfg.step_size):
        t = test_start + offset
        t_end = min(t + cfg.step_size, n)
        sl_oos = slice(offset, offset + (t_end - t))

        tr_start = 0 if cfg.window_mode == "expanding" else max(0, t - cfg.train_window)
        val_len = max(15, int(round((t - tr_start) * cfg.val_ratio)))
        split_idx = t - val_len

        Xs_tr, Xm_tr, Y_tr = dataset.X_sent[tr_start:split_idx], dataset.X_mkt[tr_start:split_idx], Y_model[tr_start:split_idx]
        Xs_va, Xm_va, Y_va = dataset.X_sent[split_idx:t], dataset.X_mkt[split_idx:t], Y_model[split_idx:t]
        Xmo_tr, Xmo_va = dataset.X_mkt_only[tr_start:split_idx], dataset.X_mkt_only[split_idx:t]
        Xs_te, Xm_te, Xmo_te = dataset.X_sent[t:t_end], dataset.X_mkt[t:t_end], dataset.X_mkt_only[t:t_end]
        prev_liq_te = dataset.Y_prev[t:t_end, 2]

        # 1) ANN Full Ensemble (Point + CQR Quantiles + 1-Step Net-of-Cost Weight)
        if not ann_full_ens or not cfg.warm_start:
            ann_full_ens = [
                _create_ann(dataset.X_sent.shape[1], dataset.X_mkt.shape[1], out_dim, dataset.regime_col_indices, cfg, use_sent_branch=True, seed_offset=k)
                for k in range(n_ens)
            ]
            ep_now = cfg.epochs
        else:
            ep_now = cfg.warm_start_epochs

        ens_preds, ens_q, ens_w, ens_tr_l, ens_va_l, ens_ep, ens_sg, ens_ag = [], [], [], [], [], [], [], []
        for m in ann_full_ens:
            lg = m.fit(Xs_tr, Xm_tr, Y_tr, Xs_va, Xm_va, Y_va, epochs=ep_now, recency_half_life=cfg.recency_half_life)
            ens_tr_l.append(lg["train_loss"])
            ens_va_l.append(lg["val_loss"])
            ens_ep.append(lg["best_epoch"])
            p_m, q_m, w_m = m.predict(Xs_te, Xm_te)
            ens_preds.append(p_m)
            ens_q.append(q_m)
            ens_w.append(w_m)
            sg, ag = m.input_sensitivities(Xs_te, Xm_te)
            ens_sg.append(sg)
            ens_ag.append(ag)

        pred_full = np.mean(ens_preds, axis=0)
        if cfg.predict_liquidity_delta:
            pred_full[:, 2] = prev_liq_te + pred_full[:, 2]
        preds["ANN_Sliding_Full"][sl_oos] = pred_full
        q_preds_ann[sl_oos] = np.mean(ens_q, axis=0)
        q_preds_emp[sl_oos] = np.quantile(dataset.Y[tr_start:t, 1], cfg.quantiles)[None, :]
        direct_weights_oos[sl_oos] = np.mean(ens_w, axis=0)
        signed_sens_list.append(np.mean(ens_sg, axis=0))
        abs_sens_list.append(np.mean(ens_ag, axis=0))

        # 2) ANN Ablation
        if ann_nosent is None or not cfg.warm_start:
            ann_nosent = _create_ann(0, dataset.X_mkt_only.shape[1], out_dim, [0], cfg, use_sent_branch=False)
            ep_ns = cfg.epochs
        else:
            ep_ns = cfg.warm_start_epochs
        ann_nosent.fit(np.zeros((len(Xmo_tr), 1)), Xmo_tr, Y_tr, np.zeros((len(Xmo_va), 1)), Xmo_va, Y_va, epochs=ep_ns, recency_half_life=cfg.recency_half_life)
        pred_ns, _, _ = ann_nosent.predict(np.zeros((len(Xmo_te), 1)), Xmo_te)
        if cfg.predict_liquidity_delta:
            pred_ns[:, 2] = prev_liq_te + pred_ns[:, 2]
        preds["ANN_No_Sentiment_Pattern"][sl_oos] = pred_ns

        # 3) Ridge Multivariate
        X_full_tr = np.concatenate([dataset.X_sent[tr_start:t], dataset.X_mkt[tr_start:t]], axis=1)
        X_full_te = np.concatenate([Xs_te, Xm_te], axis=1)
        pred_rdg = ridge_fit_predict(X_full_tr, Y_model[tr_start:t], X_full_te, alpha=40.0)
        if cfg.predict_liquidity_delta:
            pred_rdg[:, 2] = prev_liq_te + pred_rdg[:, 2]
        preds["Ridge_Multivariate"][sl_oos] = pred_rdg

        # 4) AR(W) + DoW
        for j, tname in enumerate(dataset.target_names):
            beta, *_ = np.linalg.lstsq(dataset.X_ar_dict[tname][tr_start:t], dataset.Y[tr_start:t, j], rcond=None)
            preds["AR_Lag5"][sl_oos, j] = dataset.X_ar_dict[tname][t:t_end] @ beta

        # 5) Naive RW & 6) Historical Mean
        preds["Naive_RW"][sl_oos] = dataset.Y_prev[t:t_end]
        win_mean = np.mean(dataset.Y[tr_start:t], axis=0)
        preds["Historical_Mean"][sl_oos] = win_mean
        train_means[sl_oos] = win_mean

        window_logs.append({
            "window_id": len(window_logs) + 1,
            "train_start": str(pd.to_datetime(dataset.dates[tr_start]).date()),
            "train_end": str(pd.to_datetime(dataset.dates[t - 1]).date()),
            "test_start": str(pd.to_datetime(dataset.dates[t]).date()),
            "test_end": str(pd.to_datetime(dataset.dates[t_end - 1]).date()),
            "n_train": int(t - tr_start), "n_test": int(t_end - t),
            "train_loss": float(np.mean(ens_tr_l)), "val_loss": float(np.mean(ens_va_l)),
            "best_epoch": int(round(np.mean(ens_ep))),
        })

    # Live T+1 forecast + CQR interval + direct optimal weight
    tr_start_live = 0 if cfg.window_mode == "expanding" else max(0, n - cfg.train_window)
    sp_live = n - max(15, int(round((n - tr_start_live) * cfg.val_ratio)))
    if not ann_full_ens:
        ann_full_ens = [
            _create_ann(dataset.X_sent.shape[1], dataset.X_mkt.shape[1], out_dim, dataset.regime_col_indices, cfg, use_sent_branch=True, seed_offset=k)
            for k in range(n_ens)
        ]
    live_ps, live_qs, live_ws = [], [], []
    for m in ann_full_ens:
        m.fit(
            dataset.X_sent[tr_start_live:sp_live], dataset.X_mkt[tr_start_live:sp_live], Y_model[tr_start_live:sp_live],
            dataset.X_sent[sp_live:n], dataset.X_mkt[sp_live:n], Y_model[sp_live:n],
            epochs=cfg.warm_start_epochs if cfg.warm_start else cfg.epochs,
            recency_half_life=cfg.recency_half_life,
        )
        lp, lq, lw = m.predict(dataset.live_X_sent, dataset.live_X_mkt)
        live_ps.append(lp[0])
        live_qs.append(lq[0])
        live_ws.append(float(lw[0]))
    live_pred, live_q, live_w = np.mean(live_ps, axis=0), np.mean(live_qs, axis=0), float(np.mean(live_ws))
    if cfg.predict_liquidity_delta:
        live_pred[2] = dataset.live_prev_log_volume + live_pred[2]

    all_feat_names = dataset.sent_feature_names + dataset.mkt_feature_names
    mean_signed_sens = np.mean(np.stack(signed_sens_list, axis=0), axis=0)
    mean_abs_sens = np.mean(np.stack(abs_sens_list, axis=0), axis=0)
    sens_df = pd.DataFrame({
        "feature": all_feat_names,
        "group": (
            ["Sentiment_1W_Pattern"] * len(dataset.sent_feature_names)
            + ["Market_Liquidity_Return"] * len(dataset.mkt_only_feature_names)
            + ["Sentiment_Market_Reaction"] * (len(dataset.mkt_feature_names) - len(dataset.mkt_only_feature_names))
        ),
    })
    for j, tname in enumerate(dataset.target_names):
        sens_df[f"signed_grad_{tname}"] = mean_signed_sens[j]
        sens_df[f"abs_grad_{tname}"] = mean_abs_sens[j]

    return {
        "backend": backend_used, "test_start_idx": int(test_start),
        "oos_dates": dataset.dates[test_start:], "oos_obs_dates": dataset.obs_dates[test_start:],
        "oos_motifs": dataset.motifs[test_start:], "oos_realized_vol_20d": dataset.realized_vol_20d[test_start:],
        "y_true": dataset.Y[test_start:], "y_prev": dataset.Y_prev[test_start:],
        "train_means": train_means, "preds": preds,
        "q_preds_ann": q_preds_ann, "q_preds_emp": q_preds_emp,
        "direct_weights_oos": direct_weights_oos,
        "window_logs": pd.DataFrame(window_logs), "sensitivity": sens_df,
        "live_forecast": {
            "last_observed_date": dataset.live_obs_date, "observed_weekly_motif": dataset.live_motif,
            "pred_next_S_t": float(live_pred[0]), "pred_next_avg_return": float(live_pred[1]),
            "pred_next_return_q10": float(live_q[0]), "pred_next_return_q50": float(live_q[1]),
            "pred_next_return_q90": float(live_q[2]), "pred_next_log_volume": float(live_pred[2]),
            "pred_next_1step_weight": live_w,
        },
    }

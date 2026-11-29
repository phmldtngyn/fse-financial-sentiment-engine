# -*- coding: utf-8 -*-
"""
src/models/ann_sentiment_dynamics.py
====================================
Module ANN Sliding-Window cho FSE Engine:
1. Quan sát và trích xuất mẫu hình tăng/giảm của chỉ số cảm xúc S_t trong cửa sổ ~1 tuần
   (mặc định W_p = 5 phiên giao dịch).
2. Mã hóa mẫu hình cảm xúc 1 tuần (Sentiment Pattern Encoder) và học quy luật phản ứng
   phi tuyến giữa cảm xúc, thanh khoản ngành ngân hàng (log_volume) và lợi suất ngành
   ngân hàng (avg_return) bằng kiến trúc Dual-Branch Coupled ANN.
3. Dự báo ngày tiếp theo (T+1) cho đồng thời [S_t, avg_return, log_volume] theo cơ chế
   Sliding Window (hoặc Expanding Window) không rò rỉ dữ liệu tương lai (zero lookahead).
4. Hỗ trợ 2 backend:
   - PyTorch (ưu tiên khi môi trường có torch, dùng autograd tính độ nhạy Jacobian).
   - NumPy MLP thuần (fallback tự động nếu chưa cài torch, đảm bảo chạy được mọi nơi).
"""
from __future__ import annotations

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
# 1. Data Auto-Discovery & Normalization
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
    """
    Tự động nạp và chuẩn hóa dữ liệu ngày gồm:
    trade_date, S_t, avg_return, log_volume, avg_range (tùy chọn).
    """
    resolved_path: Path | None = None
    if input_path:
        p = Path(input_path)
        resolved_path = p if p.is_absolute() else (repo_root / p)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu đầu vào: {resolved_path}")
    else:
        cands = candidate_paths or [
            "s_t_daily_model_vs_gemini.csv",
            "data/processed/banking_with_sentiment_vietstock.parquet",
            "data/processed/banking_with_sentiment.parquet",
        ]
        for rel in cands:
            cand = repo_root / rel
            if cand.exists():
                resolved_path = cand
                break
        if resolved_path is None:
            raise FileNotFoundError(
                "Không tìm thấy dữ liệu sentiment + ngân hàng trong repo. "
                "Hãy truyền --input <đường_dẫn_csv_hoặc_parquet>."
            )

    if resolved_path.suffix.lower() == ".parquet":
        raw = pd.read_parquet(resolved_path)
    else:
        raw = pd.read_csv(resolved_path)

    raw.columns = [str(c).strip().lstrip("\ufeff") for c in raw.columns]
    cols = list(raw.columns)

    # Nếu có cột S_t_source (từ banking_with_sentiment_vietstock.parquet)
    if "S_t_source" in cols:
        src_vals = raw["S_t_source"].astype(str).str.lower()
        want = sentiment_source.lower()
        if want in set(src_vals):
            raw = raw[src_vals == want].copy()

    date_col = _find_col(cols, ["trade_date", "date", "ngay"])
    if date_col is None:
        raise ValueError(f"Không tìm thấy cột ngày trong {resolved_path.name}. Cột hiện có: {cols}")

    # Chọn cột sentiment theo sentiment_source
    want = sentiment_source.lower()
    if want == "model":
        sent_col = _find_col(cols, ["S_model", "s_model", "S_t_model", "S_t", "Sentiment_NLP"])
    else:
        sent_col = _find_col(cols, ["S_t", "S_t_gemini", "Sentiment_NLP", "S_model"])
    if sent_col is None:
        raise ValueError(f"Không tìm thấy cột cảm xúc trong {resolved_path.name}. Cột hiện có: {cols}")

    ret_col = _find_col(cols, ["avg_return", "return", "ret"])
    if ret_col is None:
        raise ValueError(f"Không tìm thấy cột lợi suất ngành ngân hàng trong {resolved_path.name}.")

    liq_col = _find_col(cols, ["log_volume", "log_vol", "total_volume", "volume"])
    if liq_col is None:
        raise ValueError(f"Không tìm thấy cột thanh khoản/khối lượng trong {resolved_path.name}.")

    rng_col = _find_col(cols, ["avg_range", "intraday_range", "range"])

    df = pd.DataFrame()
    df["trade_date"] = pd.to_datetime(raw[date_col], errors="coerce").dt.normalize()
    df["S_t"] = pd.to_numeric(raw[sent_col], errors="coerce")
    df["avg_return"] = pd.to_numeric(raw[ret_col], errors="coerce")

    liq_vals = pd.to_numeric(raw[liq_col], errors="coerce")
    if liq_col.lower() in ("total_volume", "volume"):
        df["log_volume"] = np.log1p(np.maximum(liq_vals, 0.0))
    else:
        df["log_volume"] = liq_vals

    if rng_col is not None:
        df["avg_range"] = pd.to_numeric(raw[rng_col], errors="coerce")

    # Nếu dữ liệu ở mức từng cổ phiếu (có trùng ngày), tổng hợp trung bình theo ngày
    df = df.dropna(subset=["trade_date"]).groupby("trade_date", as_index=False).mean(numeric_only=True)
    df = df.sort_values("trade_date").reset_index(drop=True)
    df = df.dropna(subset=["S_t", "avg_return", "log_volume"]).reset_index(drop=True)

    meta = {
        "source_file": str(resolved_path),
        "sentiment_source": sentiment_source,
        "sentiment_column_used": sent_col,
        "return_column_used": ret_col,
        "liquidity_column_used": liq_col,
        "has_avg_range": "avg_range" in df.columns,
        "n_rows": int(len(df)),
        "date_start": str(df["trade_date"].min().date()) if len(df) else "",
        "date_end": str(df["trade_date"].max().date()) if len(df) else "",
    }
    return df, meta


# --------------------------------------------------------------------------- #
# 2. 1-Week Sentiment Pattern & Reaction Feature Engineering
# --------------------------------------------------------------------------- #
def classify_weekly_motif(s_window: np.ndarray, flat_threshold: float = 0.02) -> str:
    """
    Phân loại mẫu hình tăng/giảm của chuỗi cảm xúc S_t trong cửa sổ ~1 tuần (W_p phiên).
    s_window: mảng theo thứ tự thời gian [S_{t-W+1}, ..., S_t].
    """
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
    dates: np.ndarray                 # Ngày dự báo T+1
    obs_dates: np.ndarray             # Ngày quan sát T
    X_sent: np.ndarray                # Nhánh mẫu hình cảm xúc 1 tuần
    X_mkt: np.ndarray                 # Nhánh thanh khoản + lợi suất + phản ứng
    X_mkt_only: np.ndarray            # Nhánh thị trường thuần (không chứa biến tương tác S_t, dùng cho Ablation)
    X_ar_dict: dict[str, np.ndarray]  # Đặc trưng AR(5)+DoW riêng cho từng target
    Y: np.ndarray                     # Giá trị thực tế ngày T+1: [S_{t+1}, avg_return_{t+1}, log_volume_{t+1}]
    Y_prev: np.ndarray                # Giá trị ngày T: [S_t, avg_return_t, log_volume_t]
    motifs: np.ndarray                # Nhãn mẫu hình cảm xúc 1 tuần tại ngày T
    sent_feature_names: list[str]
    mkt_feature_names: list[str]
    mkt_only_feature_names: list[str]
    target_names: list[str]
    live_X_sent: np.ndarray           # Vector đặc trưng của ngày cuối cùng T_end để dự báo T_end + 1
    live_X_mkt: np.ndarray
    live_obs_date: str
    live_motif: str


def build_weekly_pattern_dataset(
    df: pd.DataFrame,
    pattern_window: int = 5,
    flat_threshold: float = 0.02,
    include_range: bool = True,
) -> FeatureDataset:
    """
    Xây dựng bộ đặc trưng Strictly Causal (chỉ dùng thông tin đến hết ngày t để dự báo t+1).
    """
    W = max(3, int(pattern_window))
    dates = df["trade_date"].to_numpy()
    S = df["S_t"].to_numpy(dtype=float)
    R = df["avg_return"].to_numpy(dtype=float)
    V = df["log_volume"].to_numpy(dtype=float)
    has_rng = include_range and ("avg_range" in df.columns)
    G = df["avg_range"].to_numpy(dtype=float) if has_rng else None
    dow = pd.to_datetime(df["trade_date"]).dt.dayofweek.to_numpy()

    # Tên đặc trưng
    sent_names = (
        [f"S_lag{k}" for k in range(W)]
        + [f"dS_lag{k}" for k in range(W - 1)]
        + [f"S_up_lag{k}" for k in range(W - 1)]
        + [
            "S_week_net_change", "S_week_mean", "S_week_std",
            "S_week_up_ratio", "S_week_streak", "S_week_slope",
            "S_accel_d2", "abs_S_t", "abs_S_week_mean",
        ]
    )

    mkt_only_names = (
        [f"liq_lag{k}" for k in range(W)]
        + ["d_liq_t", "liq_shock_week", "liq_week_slope"]
        + [f"ret_lag{k}" for k in range(W)]
        + ["ret_week_cum", "ret_week_std", "ret_week_pos_ratio"]
    )
    if has_rng:
        mkt_only_names += ["range_t", "range_week_mean"]
    mkt_only_names += ["dow_tue", "dow_wed", "dow_thu", "dow_fri"]

    reaction_names = [
        "react_S_x_liq_shock",
        "react_absS_x_liq_shock",
        "react_S_x_ret",
        "react_dS_x_dliq",
        "react_dS_x_ret",
    ]
    mkt_names = mkt_only_names + reaction_names

    t_idx_x = np.arange(W, dtype=float)
    t_idx_c = t_idx_x - np.mean(t_idx_x)
    t_idx_denom = float(np.dot(t_idx_c, t_idx_c)) + 1e-12

    def _extract_row(t: int) -> tuple[list[float], list[float], list[float], str]:
        s_win = S[t - W + 1:t + 1]   # chronological [t-W+1 .. t]
        r_win = R[t - W + 1:t + 1]
        v_win = V[t - W + 1:t + 1]

        s_lags = [float(S[t - k]) for k in range(W)]
        ds_win = np.diff(s_win)      # length W-1, chronological
        ds_lags = [float(ds_win[-1 - k]) for k in range(W - 1)]
        s_up_lags = [1.0 if d > flat_threshold else (-1.0 if d < -flat_threshold else 0.0) for d in ds_lags]

        s_net = float(s_win[-1] - s_win[0])
        s_mean = float(np.mean(s_win))
        s_std = float(np.std(s_win))
        s_up_ratio = float(np.mean(ds_win > flat_threshold))
        # Streak liên tiếp ở cuối cửa sổ 1 tuần
        streak = 0.0
        for d in ds_lags:
            if d > flat_threshold and streak >= 0:
                streak += 1.0
            elif d < -flat_threshold and streak <= 0:
                streak -= 1.0
            else:
                break
        s_slope = float(np.dot(t_idx_c, s_win - s_mean) / t_idx_denom)
        s_accel = float(ds_lags[0] - ds_lags[1]) if len(ds_lags) >= 2 else 0.0
        abs_s_t = float(abs(S[t]))
        abs_s_mean = float(np.mean(np.abs(s_win)))

        sent_vec = (
            s_lags + ds_lags + s_up_lags
            + [s_net, s_mean, s_std, s_up_ratio, streak, s_slope, s_accel, abs_s_t, abs_s_mean]
        )

        # Market features
        v_lags = [float(V[t - k]) for k in range(W)]
        dv_t = float(V[t] - V[t - 1])
        v_mean = float(np.mean(v_win))
        v_shock = float(V[t] - v_mean)
        v_slope = float(np.dot(t_idx_c, v_win - v_mean) / t_idx_denom)

        r_lags = [float(R[t - k]) for k in range(W)]
        r_cum = float(np.prod(1.0 + r_win) - 1.0)
        r_std = float(np.std(r_win))
        r_pos_ratio = float(np.mean(r_win > 0.0))

        mkt_only_vec = v_lags + [dv_t, v_shock, v_slope] + r_lags + [r_cum, r_std, r_pos_ratio]
        if has_rng and G is not None:
            g_win = G[t - W + 1:t + 1]
            mkt_only_vec += [float(G[t]), float(np.mean(g_win))]

        dow_t = int(dow[t])
        mkt_only_vec += [1.0 if dow_t == d else 0.0 for d in (1, 2, 3, 4)]

        # Reaction terms (sentiment <-> liquidity & banking return)
        react_vec = [
            float(S[t] * v_shock),
            float(abs_s_t * v_shock),
            float(S[t] * R[t]),
            float(ds_lags[0] * dv_t),
            float(ds_lags[0] * R[t]),
        ]
        mkt_vec = mkt_only_vec + react_vec
        motif = classify_weekly_motif(s_win, flat_threshold=flat_threshold)
        return sent_vec, mkt_vec, mkt_only_vec, motif

    X_sent_list, X_mkt_list, X_mkt_only_list = [], [], []
    Y_list, Y_prev_list, d_pred, d_obs, motifs = [], [], [], [], []
    ar_lists: dict[str, list[list[float]]] = {"S_t": [], "avg_return": [], "log_volume": []}

    n = len(df)
    if n <= W + 15:
        raise ValueError(f"Chuỗi dữ liệu quá ngắn (n={n}) so với cửa sổ mẫu hình W={W}.")

    for t in range(W - 1, n - 1):
        sv, mv, mov, motif = _extract_row(t)
        X_sent_list.append(sv)
        X_mkt_list.append(mv)
        X_mkt_only_list.append(mov)
        Y_list.append([S[t + 1], R[t + 1], V[t + 1]])
        Y_prev_list.append([S[t], R[t], V[t]])
        d_pred.append(dates[t + 1])
        d_obs.append(dates[t])
        motifs.append(motif)

        dow_dummies = [1.0 if int(dow[t]) == d else 0.0 for d in (1, 2, 3, 4)]
        ar_lists["S_t"].append([1.0] + [float(S[t - k]) for k in range(W)] + dow_dummies)
        ar_lists["avg_return"].append([1.0] + [float(R[t - k]) for k in range(W)] + dow_dummies)
        ar_lists["log_volume"].append([1.0] + [float(V[t - k]) for k in range(W)] + dow_dummies)

    # Live feature row tại ngày cuối cùng n-1 để dự báo ngày kế tiếp (T_end + 1)
    live_sv, live_mv, _, live_motif = _extract_row(n - 1)

    return FeatureDataset(
        dates=np.array(d_pred),
        obs_dates=np.array(d_obs),
        X_sent=np.array(X_sent_list, dtype=float),
        X_mkt=np.array(X_mkt_list, dtype=float),
        X_mkt_only=np.array(X_mkt_only_list, dtype=float),
        X_ar_dict={k: np.array(v, dtype=float) for k, v in ar_lists.items()},
        Y=np.array(Y_list, dtype=float),
        Y_prev=np.array(Y_prev_list, dtype=float),
        motifs=np.array(motifs),
        sent_feature_names=sent_names,
        mkt_feature_names=mkt_names,
        mkt_only_feature_names=mkt_only_names,
        target_names=["S_t", "avg_return", "log_volume"],
        live_X_sent=np.array(live_sv, dtype=float).reshape(1, -1),
        live_X_mkt=np.array(live_mv, dtype=float).reshape(1, -1),
        live_obs_date=str(pd.to_datetime(dates[-1]).date()),
        live_motif=live_motif,
    )


# --------------------------------------------------------------------------- #
# 3. Causal StandardScaler & Linear Baselines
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
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return X_scaled * self.std_ + self.mean_


def ridge_fit_predict(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 10.0,
) -> np.ndarray:
    """Closed-form Ridge Regression chuẩn hóa (không bias penalty)."""
    sc_x = CausalScaler().fit(X_train)
    sc_y = CausalScaler().fit(Y_train)
    Xtr = sc_x.transform(X_train)
    Ytr = sc_y.transform(Y_train)
    Xte = sc_x.transform(X_test)

    n_feat = Xtr.shape[1]
    reg = alpha * np.eye(n_feat)
    W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
    Y_pred_s = Xte @ W
    return sc_y.inverse_transform(Y_pred_s)


# --------------------------------------------------------------------------- #
# 4A. PyTorch Dual-Branch Coupled Reaction ANN
# --------------------------------------------------------------------------- #
if HAS_TORCH:
    class _TorchDualBranchNet(nn.Module):
        def __init__(
            self,
            sent_dim: int,
            mkt_dim: int,
            out_dim: int,
            pattern_latent_dim: int = 16,
            market_latent_dim: int = 32,
            hidden_dims: list[int] | None = None,
            dropout: float = 0.20,
            use_sent_branch: bool = True,
        ) -> None:
            super().__init__()
            self.use_sent_branch = use_sent_branch and (sent_dim > 0)
            h_dims = hidden_dims or [64, 32]

            if self.use_sent_branch:
                self.sent_encoder = nn.Sequential(
                    nn.Linear(sent_dim, pattern_latent_dim * 2),
                    nn.LayerNorm(pattern_latent_dim * 2),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(pattern_latent_dim * 2, pattern_latent_dim),
                    nn.SiLU(),
                )
            else:
                self.sent_encoder = None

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

            layers: list[nn.Module] = []
            in_d = fused_dim
            for hd in h_dims:
                layers.extend([
                    nn.Linear(in_d, hd),
                    nn.LayerNorm(hd),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ])
                in_d = hd
            self.fusion_mlp = nn.Sequential(*layers)
            self.head = nn.Linear(in_d, out_dim)
            self.skip = nn.Linear(fused_dim, out_dim)

        def forward(self, x_sent: torch.Tensor, x_mkt: torch.Tensor) -> torch.Tensor:
            z_mkt = self.mkt_encoder(x_mkt)
            if self.use_sent_branch and self.sent_encoder is not None and self.mkt_to_gate is not None:
                z_sent = self.sent_encoder(x_sent)
                gate = torch.sigmoid(self.mkt_to_gate(z_mkt))
                z_react = z_sent * gate
                fused = torch.cat([z_sent, z_mkt, z_react], dim=-1)
            else:
                fused = z_mkt
            h = self.fusion_mlp(fused)
            return self.head(h) + 0.1 * self.skip(fused)


class TorchANNRegressor:
    """Wrapper huấn luyện PyTorch Dual-Branch ANN với Early Stopping, Warm-Start và Gradient Sensitivity."""

    def __init__(
        self,
        sent_dim: int,
        mkt_dim: int,
        out_dim: int,
        pattern_latent_dim: int = 16,
        market_latent_dim: int = 32,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.20,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 32,
        patience: int = 12,
        grad_clip_norm: float = 1.0,
        loss_weights: list[float] | None = None,
        use_sent_branch: bool = True,
        seed: int = 42,
    ) -> None:
        self.sent_dim = sent_dim
        self.mkt_dim = mkt_dim
        self.out_dim = out_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.use_sent_branch = use_sent_branch
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.net = _TorchDualBranchNet(
            sent_dim=sent_dim,
            mkt_dim=mkt_dim,
            out_dim=out_dim,
            pattern_latent_dim=pattern_latent_dim,
            market_latent_dim=market_latent_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
            use_sent_branch=use_sent_branch,
        ).to(self.device)

        w = loss_weights or [1.0] * out_dim
        self.loss_weights = torch.tensor(w, dtype=torch.float32, device=self.device)
        self.sc_sent = CausalScaler()
        self.sc_mkt = CausalScaler()
        self.sc_y = CausalScaler()

    def fit(
        self,
        X_sent_tr: np.ndarray,
        X_mkt_tr: np.ndarray,
        Y_tr: np.ndarray,
        X_sent_val: np.ndarray,
        X_mkt_val: np.ndarray,
        Y_val: np.ndarray,
        epochs: int = 80,
    ) -> dict[str, float]:
        self.sc_sent.fit(X_sent_tr)
        self.sc_mkt.fit(X_mkt_tr)
        self.sc_y.fit(Y_tr)

        xs_tr = torch.tensor(self.sc_sent.transform(X_sent_tr), dtype=torch.float32, device=self.device)
        xm_tr = torch.tensor(self.sc_mkt.transform(X_mkt_tr), dtype=torch.float32, device=self.device)
        y_tr = torch.tensor(self.sc_y.transform(Y_tr), dtype=torch.float32, device=self.device)

        xs_va = torch.tensor(self.sc_sent.transform(X_sent_val), dtype=torch.float32, device=self.device)
        xm_va = torch.tensor(self.sc_mkt.transform(X_mkt_val), dtype=torch.float32, device=self.device)
        y_va = torch.tensor(self.sc_y.transform(Y_val), dtype=torch.float32, device=self.device)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_val = float("inf")
        best_state = None
        best_epoch = 0
        no_improve = 0
        n_tr = len(xs_tr)
        rng = np.random.default_rng(self.seed)

        for ep in range(1, epochs + 1):
            self.net.train()
            idx = rng.permutation(n_tr)
            for start in range(0, n_tr, self.batch_size):
                b = idx[start:start + self.batch_size]
                opt.zero_grad()
                pred = self.net(xs_tr[b], xm_tr[b])
                loss = torch.mean(((pred - y_tr[b]) ** 2) * self.loss_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip_norm)
                opt.step()

            self.net.eval()
            with torch.no_grad():
                v_pred = self.net(xs_va, xm_va)
                v_loss = float(torch.mean(((v_pred - y_va) ** 2) * self.loss_weights).item())

            if v_loss < best_val - 1e-6:
                best_val = v_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        self.net.eval()
        with torch.no_grad():
            tr_loss = float(torch.mean(((self.net(xs_tr, xm_tr) - y_tr) ** 2) * self.loss_weights).item())
        return {"train_loss": tr_loss, "val_loss": best_val, "best_epoch": float(best_epoch)}

    def predict(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> np.ndarray:
        self.net.eval()
        xs = torch.tensor(self.sc_sent.transform(X_sent), dtype=torch.float32, device=self.device)
        xm = torch.tensor(self.sc_mkt.transform(X_mkt), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            out_s = self.net(xs, xm).cpu().numpy()
        return self.sc_y.inverse_transform(out_s)

    def input_sensitivities(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tính độ nhạy trung bình |d y_hat_j / d x_i| và dấu d y_hat_j / d x_i trên thang chuẩn hóa."""
        self.net.eval()
        xs = torch.tensor(self.sc_sent.transform(X_sent), dtype=torch.float32, device=self.device, requires_grad=True)
        xm = torch.tensor(self.sc_mkt.transform(X_mkt), dtype=torch.float32, device=self.device, requires_grad=True)
        out = self.net(xs, xm)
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
# 4B. Pure-NumPy MLP Fallback (Adam + Tanh/SiLU + Early Stopping + Backprop Gradients)
# --------------------------------------------------------------------------- #
class NumpyANNRegressor:
    """
    Mạng nơ-ron nhân tạo (ANN) đa tầng thuần NumPy với Adam + Weight Decay + Early Stopping.
    Dùng làm fallback tự động khi môi trường không có PyTorch.
    """

    def __init__(
        self,
        sent_dim: int,
        mkt_dim: int,
        out_dim: int,
        hidden_dims: list[int] | None = None,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        batch_size: int = 32,
        patience: int = 12,
        loss_weights: list[float] | None = None,
        use_sent_branch: bool = True,
        seed: int = 42,
    ) -> None:
        self.sent_dim = sent_dim
        self.mkt_dim = mkt_dim
        self.out_dim = out_dim
        self.use_sent_branch = use_sent_branch and (sent_dim > 0)
        self.in_dim = (sent_dim + mkt_dim) if self.use_sent_branch else mkt_dim
        self.h_dims = hidden_dims or [48, 24]
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.patience = patience
        self.loss_weights = np.array(loss_weights or [1.0] * out_dim, dtype=float)
        self.seed = seed

        rng = np.random.default_rng(seed)
        dims = [self.in_dim, *self.h_dims, out_dim]
        self.weights = [
            rng.normal(0.0, np.sqrt(2.0 / (dims[i] + dims[i + 1])), size=(dims[i], dims[i + 1]))
            for i in range(len(dims) - 1)
        ]
        self.biases = [np.zeros((1, dims[i + 1]), dtype=float) for i in range(len(dims) - 1)]
        self.sc_sent = CausalScaler()
        self.sc_mkt = CausalScaler()
        self.sc_y = CausalScaler()

    def _concat(self, X_sent: np.ndarray, X_mkt: np.ndarray, fit_scalers: bool = False) -> np.ndarray:
        if fit_scalers:
            self.sc_sent.fit(X_sent)
            self.sc_mkt.fit(X_mkt)
        xm = self.sc_mkt.transform(X_mkt)
        if self.use_sent_branch:
            xs = self.sc_sent.transform(X_sent)
            return np.concatenate([xs, xm], axis=1)
        return xm

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        acts = [X]
        zs = []
        a = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ W + b
            zs.append(z)
            if i < len(self.weights) - 1:
                a = np.tanh(z)
            else:
                a = z
            acts.append(a)
        return acts, zs

    def fit(
        self,
        X_sent_tr: np.ndarray,
        X_mkt_tr: np.ndarray,
        Y_tr: np.ndarray,
        X_sent_val: np.ndarray,
        X_mkt_val: np.ndarray,
        Y_val: np.ndarray,
        epochs: int = 80,
    ) -> dict[str, float]:
        Xtr = self._concat(X_sent_tr, X_mkt_tr, fit_scalers=True)
        self.sc_y.fit(Y_tr)
        Ytr = self.sc_y.transform(Y_tr)

        Xva = self._concat(X_sent_val, X_mkt_val, fit_scalers=False)
        Yva = self.sc_y.transform(Y_val)

        mW = [np.zeros_like(w) for w in self.weights]
        vW = [np.zeros_like(w) for w in self.weights]
        mb = [np.zeros_like(b) for b in self.biases]
        vb = [np.zeros_like(b) for b in self.biases]
        t_step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        best_val = float("inf")
        best_params = None
        best_epoch = 0
        no_improve = 0
        rng = np.random.default_rng(self.seed)
        n_tr = len(Xtr)

        for ep in range(1, epochs + 1):
            idx = rng.permutation(n_tr)
            for start in range(0, n_tr, self.batch_size):
                b = idx[start:start + self.batch_size]
                xb, yb = Xtr[b], Ytr[b]
                acts, zs = self._forward(xb)
                pred = acts[-1]
                # Gradient of weighted MSE
                d_out = (2.0 / len(xb)) * (pred - yb) * self.loss_weights / self.out_dim

                t_step += 1
                delta = d_out
                for layer in range(len(self.weights) - 1, -1, -1):
                    gW = acts[layer].T @ delta + self.weight_decay * self.weights[layer]
                    gb = np.sum(delta, axis=0, keepdims=True)
                    if layer > 0:
                        delta = (delta @ self.weights[layer].T) * (1.0 - np.tanh(zs[layer - 1]) ** 2)

                    # Adam update
                    mW[layer] = beta1 * mW[layer] + (1.0 - beta1) * gW
                    vW[layer] = beta2 * vW[layer] + (1.0 - beta2) * (gW ** 2)
                    mW_hat = mW[layer] / (1.0 - beta1 ** t_step)
                    vW_hat = vW[layer] / (1.0 - beta2 ** t_step)
                    self.weights[layer] -= self.lr * mW_hat / (np.sqrt(vW_hat) + eps)

                    mb[layer] = beta1 * mb[layer] + (1.0 - beta1) * gb
                    vb[layer] = beta2 * vb[layer] + (1.0 - beta2) * (gb ** 2)
                    mb_hat = mb[layer] / (1.0 - beta1 ** t_step)
                    vb_hat = vb[layer] / (1.0 - beta2 ** t_step)
                    self.biases[layer] -= self.lr * mb_hat / (np.sqrt(vb_hat) + eps)

            v_pred = self._forward(Xva)[0][-1]
            v_loss = float(np.mean(((v_pred - Yva) ** 2) * self.loss_weights))
            if v_loss < best_val - 1e-6:
                best_val = v_loss
                best_epoch = ep
                best_params = ([w.copy() for w in self.weights], [b.copy() for b in self.biases])
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_params is not None:
            self.weights, self.biases = best_params

        tr_pred = self._forward(Xtr)[0][-1]
        tr_loss = float(np.mean(((tr_pred - Ytr) ** 2) * self.loss_weights))
        return {"train_loss": tr_loss, "val_loss": best_val, "best_epoch": float(best_epoch)}

    def predict(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> np.ndarray:
        X = self._concat(X_sent, X_mkt, fit_scalers=False)
        out_s = self._forward(X)[0][-1]
        return self.sc_y.inverse_transform(out_s)

    def input_sensitivities(self, X_sent: np.ndarray, X_mkt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tính Jacobian giải tích d y_hat_j / d x_i bằng backpropagation ngược về đầu vào."""
        X = self._concat(X_sent, X_mkt, fit_scalers=False)
        acts, zs = self._forward(X)
        signed_list, abs_list = [], []
        for j in range(self.out_dim):
            delta = np.zeros_like(acts[-1])
            delta[:, j] = 1.0
            for layer in range(len(self.weights) - 1, -1, -1):
                delta = delta @ self.weights[layer].T
                if layer > 0:
                    delta = delta * (1.0 - np.tanh(zs[layer - 1]) ** 2)
            # Nếu không dùng nhánh sentiment, pad 0 cho đồng bộ kích thước
            if not self.use_sent_branch:
                delta = np.concatenate([np.zeros((len(X), self.sent_dim)), delta], axis=1)
            signed_list.append(np.mean(delta, axis=0))
            abs_list.append(np.mean(np.abs(delta), axis=0))
        return np.array(signed_list), np.array(abs_list)


# --------------------------------------------------------------------------- #
# 5. Sliding-Window Walk-Forward Engine
# --------------------------------------------------------------------------- #
@dataclass
class SlidingWindowConfig:
    window_mode: str = "sliding"
    train_window: int = 252
    val_ratio: float = 0.15
    step_size: int = 20
    test_size: int = 400
    warm_start: bool = True
    backend: str = "auto"
    pattern_latent_dim: int = 16
    market_latent_dim: int = 32
    hidden_dims: list[int] = field(default_factory=lambda: [64, 32])
    dropout: float = 0.20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 80
    warm_start_epochs: int = 30
    batch_size: int = 32
    early_stopping_patience: int = 12
    grad_clip_norm: float = 1.0
    loss_weights: list[float] = field(default_factory=lambda: [1.0, 1.5, 1.0])
    seed: int = 42


def _create_ann(
    sent_dim: int,
    mkt_dim: int,
    out_dim: int,
    cfg: SlidingWindowConfig,
    use_sent_branch: bool = True,
) -> TorchANNRegressor | NumpyANNRegressor:
    use_torch = (cfg.backend == "torch") or (cfg.backend == "auto" and HAS_TORCH)
    if use_torch and HAS_TORCH:
        return TorchANNRegressor(
            sent_dim=sent_dim,
            mkt_dim=mkt_dim,
            out_dim=out_dim,
            pattern_latent_dim=cfg.pattern_latent_dim,
            market_latent_dim=cfg.market_latent_dim,
            hidden_dims=cfg.hidden_dims,
            dropout=cfg.dropout,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            batch_size=cfg.batch_size,
            patience=cfg.early_stopping_patience,
            grad_clip_norm=cfg.grad_clip_norm,
            loss_weights=cfg.loss_weights,
            use_sent_branch=use_sent_branch,
            seed=cfg.seed,
        )
    return NumpyANNRegressor(
        sent_dim=sent_dim,
        mkt_dim=mkt_dim,
        out_dim=out_dim,
        hidden_dims=cfg.hidden_dims,
        lr=max(cfg.learning_rate * 2.5, 1e-3),
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        patience=cfg.early_stopping_patience,
        loss_weights=cfg.loss_weights,
        use_sent_branch=use_sent_branch,
        seed=cfg.seed,
    )


def run_sliding_window_experiment(
    dataset: FeatureDataset,
    cfg: SlidingWindowConfig,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Thực thi huấn luyện và dự báo Walk-Forward theo Sliding Window (hoặc Expanding Window)
    cho 6 mô hình song song trên cùng 1 tập ngày OOS:
      1. ANN_Sliding_Full          (Đề xuất: Nhánh mẫu hình cảm xúc 1 tuần + Thanh khoản + Lợi suất + Tương tác)
      2. ANN_No_Sentiment_Pattern  (Ablation: ANN chỉ có thanh khoản & lợi suất, bỏ mẫu hình cảm xúc)
      3. Ridge_Multivariate        (Tuyến tính trên cùng toàn bộ đặc trưng của ANN_Sliding_Full)
      4. AR_Lag5                   (Tự hồi quy tuyến tính AR(W) + Day-of-Week)
      5. Naive_RW                  (Random Walk: y_hat_{t+1} = y_t)
      6. Historical_Mean           (Trung bình cửa sổ train liền trước)
    """
    n = len(dataset.Y)
    min_train = max(60, min(cfg.train_window, n - 30))
    test_size = min(cfg.test_size, max(20, n - min_train))
    test_start = n - test_size
    if test_start < 50:
        raise ValueError(f"Không đủ dữ liệu train ({test_start}) trước tập test ({test_size}).")

    backend_used = "torch" if ((cfg.backend == "torch" or cfg.backend == "auto") and HAS_TORCH) else "numpy"
    if verbose:
        print(
            f"[ANN-Dynamics] Backend={backend_used} | Mode={cfg.window_mode} | "
            f"TrainWin={cfg.train_window} | Step={cfg.step_size} | OOS={test_size} (N={n})"
        )

    out_dim = dataset.Y.shape[1]
    model_names = [
        "ANN_Sliding_Full",
        "ANN_No_Sentiment_Pattern",
        "Ridge_Multivariate",
        "AR_Lag5",
        "Naive_RW",
        "Historical_Mean",
    ]
    preds = {m: np.full((test_size, out_dim), np.nan, dtype=float) for m in model_names}
    train_means = np.full((test_size, out_dim), np.nan, dtype=float)
    window_logs: list[dict[str, Any]] = []
    signed_sens_list, abs_sens_list = [], []

    ann_full: TorchANNRegressor | NumpyANNRegressor | None = None
    ann_nosent: TorchANNRegressor | NumpyANNRegressor | None = None

    for offset in range(0, test_size, cfg.step_size):
        t = test_start + offset
        t_end = min(t + cfg.step_size, n)
        sl_oos = slice(offset, offset + (t_end - t))

        tr_start = 0 if cfg.window_mode == "expanding" else max(0, t - cfg.train_window)
        tr_len = t - tr_start
        val_len = max(12, int(round(tr_len * cfg.val_ratio)))
        split_idx = t - val_len

        Xs_tr, Xm_tr, Y_tr = dataset.X_sent[tr_start:split_idx], dataset.X_mkt[tr_start:split_idx], dataset.Y[tr_start:split_idx]
        Xs_va, Xm_va, Y_va = dataset.X_sent[split_idx:t], dataset.X_mkt[split_idx:t], dataset.Y[split_idx:t]
        Xmo_tr, Xmo_va = dataset.X_mkt_only[tr_start:split_idx], dataset.X_mkt_only[split_idx:t]

        Xs_te = dataset.X_sent[t:t_end]
        Xm_te = dataset.X_mkt[t:t_end]
        Xmo_te = dataset.X_mkt_only[t:t_end]

        # 1) ANN Full (warm-start hoặc khởi tạo mới)
        if ann_full is None or not cfg.warm_start:
            ann_full = _create_ann(dataset.X_sent.shape[1], dataset.X_mkt.shape[1], out_dim, cfg, use_sent_branch=True)
            ep_now = cfg.epochs
        else:
            ep_now = cfg.warm_start_epochs
        log_full = ann_full.fit(Xs_tr, Xm_tr, Y_tr, Xs_va, Xm_va, Y_va, epochs=ep_now)
        preds["ANN_Sliding_Full"][sl_oos] = ann_full.predict(Xs_te, Xm_te)

        # Gradient sensitivity trên khối test hiện tại
        s_grad, a_grad = ann_full.input_sensitivities(Xs_te, Xm_te)
        signed_sens_list.append(s_grad)
        abs_sens_list.append(a_grad)

        # 2) ANN Ablation (bỏ mẫu hình cảm xúc và biến tương tác cảm xúc)
        if ann_nosent is None or not cfg.warm_start:
            ann_nosent = _create_ann(0, dataset.X_mkt_only.shape[1], out_dim, cfg, use_sent_branch=False)
            ep_ns = cfg.epochs
        else:
            ep_ns = cfg.warm_start_epochs
        zeros_tr = np.zeros((len(Xmo_tr), 1))
        zeros_va = np.zeros((len(Xmo_va), 1))
        zeros_te = np.zeros((len(Xmo_te), 1))
        ann_nosent.fit(zeros_tr, Xmo_tr, Y_tr, zeros_va, Xmo_va, Y_va, epochs=ep_ns)
        preds["ANN_No_Sentiment_Pattern"][sl_oos] = ann_nosent.predict(zeros_te, Xmo_te)

        # 3) Ridge Multivariate trên toàn bộ cửa sổ [tr_start:t]
        X_full_tr = np.concatenate([dataset.X_sent[tr_start:t], dataset.X_mkt[tr_start:t]], axis=1)
        X_full_te = np.concatenate([Xs_te, Xm_te], axis=1)
        preds["Ridge_Multivariate"][sl_oos] = ridge_fit_predict(X_full_tr, dataset.Y[tr_start:t], X_full_te, alpha=15.0)

        # 4) AR(W) + DoW riêng từng target
        for j, tname in enumerate(dataset.target_names):
            X_ar_tr = dataset.X_ar_dict[tname][tr_start:t]
            y_ar_tr = dataset.Y[tr_start:t, j]
            X_ar_te = dataset.X_ar_dict[tname][t:t_end]
            beta, *_ = np.linalg.lstsq(X_ar_tr, y_ar_tr, rcond=None)
            preds["AR_Lag5"][sl_oos, j] = X_ar_te @ beta

        # 5) Naive Random Walk
        preds["Naive_RW"][sl_oos] = dataset.Y_prev[t:t_end]

        # 6) Historical Window Mean
        win_mean = np.mean(dataset.Y[tr_start:t], axis=0)
        preds["Historical_Mean"][sl_oos] = win_mean
        train_means[sl_oos] = win_mean

        window_logs.append({
            "window_id": len(window_logs) + 1,
            "train_start": str(pd.to_datetime(dataset.dates[tr_start]).date()),
            "train_end": str(pd.to_datetime(dataset.dates[t - 1]).date()),
            "test_start": str(pd.to_datetime(dataset.dates[t]).date()),
            "test_end": str(pd.to_datetime(dataset.dates[t_end - 1]).date()),
            "n_train": int(t - tr_start),
            "n_test": int(t_end - t),
            "train_loss": log_full["train_loss"],
            "val_loss": log_full["val_loss"],
            "best_epoch": int(log_full["best_epoch"]),
        })

    # Dự báo sống cho ngày tiếp theo (T_end + 1) bằng mô hình cập nhật trên cửa sổ mới nhất
    tr_start_live = 0 if cfg.window_mode == "expanding" else max(0, n - cfg.train_window)
    val_len_live = max(12, int(round((n - tr_start_live) * cfg.val_ratio)))
    sp_live = n - val_len_live
    if ann_full is None:
        ann_full = _create_ann(dataset.X_sent.shape[1], dataset.X_mkt.shape[1], out_dim, cfg, use_sent_branch=True)
    ann_full.fit(
        dataset.X_sent[tr_start_live:sp_live], dataset.X_mkt[tr_start_live:sp_live], dataset.Y[tr_start_live:sp_live],
        dataset.X_sent[sp_live:n], dataset.X_mkt[sp_live:n], dataset.Y[sp_live:n],
        epochs=cfg.warm_start_epochs if cfg.warm_start else cfg.epochs,
    )
    live_pred = ann_full.predict(dataset.live_X_sent, dataset.live_X_mkt)[0]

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
        "backend": backend_used,
        "test_start_idx": int(test_start),
        "oos_dates": dataset.dates[test_start:],
        "oos_obs_dates": dataset.obs_dates[test_start:],
        "oos_motifs": dataset.motifs[test_start:],
        "y_true": dataset.Y[test_start:],
        "y_prev": dataset.Y_prev[test_start:],
        "train_means": train_means,
        "preds": preds,
        "window_logs": pd.DataFrame(window_logs),
        "sensitivity": sens_df,
        "live_forecast": {
            "last_observed_date": dataset.live_obs_date,
            "observed_weekly_motif": dataset.live_motif,
            "pred_next_S_t": float(live_pred[0]),
            "pred_next_avg_return": float(live_pred[1]),
            "pred_next_log_volume": float(live_pred[2]),
        },
    }

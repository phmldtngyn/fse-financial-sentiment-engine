"""Multi-architecture deep learning models, Regime-Gated MoE, and Online Adaptive CQR
for the FSE Financial Sentiment Engine.

Implements 4 strictly causal neural architectures sharing an identical input/output
contract (continuous regression + quantile VaR + 1-Step Net-of-Cost portfolio weight):
  1. ANNSentimentNet          — MLP + Linear AR Skip + Volatility-Regime Gate (Core)
  2. BiLSTMEncoderDecoderNet  — Strictly causal past-window Bi-LSTM Encoder + Attention Decoder
  3. SentimentTransformerNet  — Causal Multi-Head Self-Attention Time-Series Encoder
  4. MambaLiteSentimentNet    — Pure-PyTorch Selective State Space Model (S6 / Mamba-Lite)

Plus two research upgrades (2025–2026 literature):
  - RegimeGatedMoE            — Volatility/sentiment-regime dynamic Mixture-of-Experts
  - OnlineAdaptiveCQR         — Online Adaptive Conformal Quantile Regression (TCP/ACI)
                                with Winkler Interval Score & Kupiec/Christoffersen tests.

Strict Anti-Leakage Guarantee:
  For any trading day t, every sequence architecture ONLY receives the causal window
  X[t - seq_len + 1 : t + 1] finalized before the 14:45 HOSE ATC cutoff on day t.
  In BiLSTMEncoderDecoderNet, the backward LSTM pass operates strictly inside that
  past window and never accesses day t + 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - allows non-torch static/unit checks
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


SUPPORTED_ARCHITECTURES = ("ann", "bilstm", "transformer", "mamba", "mambaformer")
TARGET_NAMES = ("pred_S_next", "pred_return", "pred_log_volume")
QUANTILE_LEVELS = (0.10, 0.50, 0.90)


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required to instantiate or train neural models. "
            "Install with: pip install torch"
        )


# ---------------------------------------------------------------------------
# Feature Engineering & Strictly Causal Scaling / Windowing
# ---------------------------------------------------------------------------


def augment_sentiment_density_features(
    df: pd.DataFrame,
    sentiment_col: str = "S_t",
    news_df: Optional[pd.DataFrame] = None,
    date_col: str = "trade_date",
    rolling_window: int = 5,
) -> pd.DataFrame:
    """Safely augment daily dataset with sentiment_variance & news_count (ICLR 2026).

    All computations are strictly causal (only using information up to day t).
    """
    out = df.copy()
    if news_df is not None and date_col in news_df.columns and date_col in out.columns:
        score_col = next(
            (c for c in ("sentiment_score", "score", "S_i") if c in news_df.columns),
            None,
        )
        if score_col is None and {"p_pos", "p_neg"}.issubset(news_df.columns):
            tmp = news_df[[date_col, "p_pos", "p_neg"]].copy()
            tmp["_s"] = tmp["p_pos"].astype(float) - tmp["p_neg"].astype(float)
            score_col = "_s"
        else:
            tmp = news_df

        if score_col is not None:
            agg = (
                tmp.groupby(date_col)[score_col]
                .agg(news_count="count", sentiment_variance="var", sentiment_sum="sum")
                .reset_index()
            )
            agg["sentiment_variance"] = agg["sentiment_variance"].fillna(0.0)
            for col in ("news_count", "sentiment_variance", "sentiment_sum"):
                if col not in out.columns:
                    out = out.merge(agg[[date_col, col]], on=date_col, how="left")
                    out[col] = out[col].fillna(0.0)

    # Fallback causal rolling dispersion when article-level file is unavailable
    if "sentiment_variance" not in out.columns:
        if sentiment_col in out.columns:
            out["sentiment_variance"] = (
                out[sentiment_col]
                .astype(float)
                .rolling(window=rolling_window, min_periods=1)
                .var()
                .fillna(0.0)
            )
        else:
            out["sentiment_variance"] = 0.0

    if "news_count" not in out.columns:
        if "n_articles" in out.columns:
            out["news_count"] = out["n_articles"].astype(float).fillna(0.0)
        elif "article_count" in out.columns:
            out["news_count"] = out["article_count"].astype(float).fillna(0.0)
        else:
            out["news_count"] = 1.0

    if "sentiment_sum" not in out.columns:
        s_vals = out[sentiment_col].astype(float).fillna(0.0) if sentiment_col in out.columns else 0.0
        out["sentiment_sum"] = s_vals * out["news_count"].astype(float)

    return out


@dataclass
class CausalScalerState:
    """Serializable strictly causal z-score scaler fitted ONLY on training rows."""

    mean: List[float]
    std: List[float]
    feature_names: List[str]
    clip_value: float = 8.0

    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        feature_names: Sequence[str],
        clip_value: float = 8.0,
    ) -> "CausalScalerState":
        arr = np.asarray(X_train, dtype=np.float64)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        return cls(
            mean=mean.tolist(),
            std=std.tolist(),
            feature_names=list(feature_names),
            clip_value=clip_value,
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        mu = np.asarray(self.mean, dtype=np.float32)
        sd = np.asarray(self.std, dtype=np.float32)
        arr = np.where(np.isfinite(arr), arr, mu)
        z = (arr - mu) / sd
        return np.clip(z, -self.clip_value, self.clip_value)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        arr = np.asarray(Z, dtype=np.float64)
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.asarray(self.std, dtype=np.float64)
        return arr * sd + mu

    def inverse_transform_col(self, z_col: np.ndarray, col_idx: int) -> np.ndarray:
        arr = np.asarray(z_col, dtype=np.float64)
        return arr * float(self.std[col_idx]) + float(self.mean[col_idx])

    def to_dict(self) -> Dict[str, object]:
        return {
            "mean": self.mean,
            "std": self.std,
            "feature_names": self.feature_names,
            "clip_value": self.clip_value,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "CausalScalerState":
        return cls(
            mean=[float(x) for x in payload["mean"]],  # type: ignore[index]
            std=[float(x) for x in payload["std"]],  # type: ignore[index]
            feature_names=[str(x) for x in payload["feature_names"]],  # type: ignore[index]
            clip_value=float(payload.get("clip_value", 8.0)),
        )


def build_causal_sequences(
    X_scaled: np.ndarray,
    seq_len: int = 20,
) -> np.ndarray:
    """Build strictly causal sliding windows of shape (N, seq_len, F).

    For index i, window i contains rows [i - seq_len + 1, ..., i].
    For early indices i < seq_len - 1, left-pads with row 0 (never future rows).
    """
    X_arr = np.asarray(X_scaled, dtype=np.float32)
    n_samples, n_features = X_arr.shape
    seq_len = max(1, int(seq_len))
    windows = np.empty((n_samples, seq_len, n_features), dtype=np.float32)
    for i in range(n_samples):
        start = i - seq_len + 1
        if start >= 0:
            windows[i] = X_arr[start : i + 1]
        else:
            pad_len = -start
            windows[i, :pad_len] = X_arr[0]
            windows[i, pad_len:] = X_arr[0 : i + 1]
    return windows


# ---------------------------------------------------------------------------
# Online Adaptive Conformal Quantile Regression (TCP / ACI — 2025/2026)
# ---------------------------------------------------------------------------


@dataclass
class OnlineAdaptiveCQR:
    """Distribution-free CQR with Online Adaptive Conformal Inference (ACI/TCP).

    Updates the effective miscoverage target alpha_t after each realized trading day:
        alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - breach_t), alpha_min, alpha_max)
    so tail-risk bounds widen immediately after a VaR breach cluster and tighten calmly
    during quiet regimes.
    """

    alpha_target: float = 0.10
    gamma: float = 0.02
    alpha_min: float = 0.01
    alpha_max: float = 0.25
    alpha_current: float = 0.10
    val_scores: List[float] = field(default_factory=list)
    max_history: int = 250

    def fit(self, y_val: np.ndarray, q_low_val: np.ndarray) -> "OnlineAdaptiveCQR":
        """Fit lower-tail non-conformity scores e_i = q_low_i - y_i on validation set."""
        y_arr = np.asarray(y_val, dtype=np.float64).ravel()
        q_arr = np.asarray(q_low_val, dtype=np.float64).ravel()
        scores = q_arr - y_arr
        self.val_scores = scores[-self.max_history :].tolist()
        self.alpha_current = float(self.alpha_target)
        return self

    def current_quantile_offset(self) -> float:
        if not self.val_scores:
            return 0.0
        scores = np.asarray(self.val_scores, dtype=np.float64)
        n = len(scores)
        level = float(np.clip(1.0 - self.alpha_current, 1.0 / (n + 1), 1.0))
        q_idx = min(1.0, math.ceil((n + 1) * level) / n)
        return float(np.quantile(scores, q_idx))

    def calibrate_lower_var(self, q_low_raw: np.ndarray) -> np.ndarray:
        """Apply current CQR/ACI offset to raw q10 forecasts."""
        offset = self.current_quantile_offset()
        return np.asarray(q_low_raw, dtype=np.float64) - offset

    def update_online(self, y_realized: float, q_low_raw: float) -> Tuple[float, bool]:
        """Settle one realized trading day and adapt alpha_current online.

        Returns (calibrated_var_used, was_breach).
        """
        var_used = float(q_low_raw) - self.current_quantile_offset()
        breach = bool(float(y_realized) < var_used)
        err = 1.0 if breach else 0.0
        self.alpha_current = float(
            np.clip(
                self.alpha_current + self.gamma * (self.alpha_target - err),
                self.alpha_min,
                self.alpha_max,
            )
        )
        self.val_scores.append(float(q_low_raw) - float(y_realized))
        if len(self.val_scores) > self.max_history:
            self.val_scores = self.val_scores[-self.max_history :]
        return var_used, breach

    def to_dict(self) -> Dict[str, object]:
        return {
            "alpha_target": self.alpha_target,
            "gamma": self.gamma,
            "alpha_min": self.alpha_min,
            "alpha_max": self.alpha_max,
            "alpha_current": self.alpha_current,
            "val_scores": self.val_scores,
            "max_history": self.max_history,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "OnlineAdaptiveCQR":
        return cls(
            alpha_target=float(payload.get("alpha_target", 0.10)),
            gamma=float(payload.get("gamma", 0.02)),
            alpha_min=float(payload.get("alpha_min", 0.01)),
            alpha_max=float(payload.get("alpha_max", 0.25)),
            alpha_current=float(payload.get("alpha_current", 0.10)),
            val_scores=[float(x) for x in payload.get("val_scores", [])],  # type: ignore[arg-type]
            max_history=int(payload.get("max_history", 250)),
        )


def compute_interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Winkler / Gneiting-Raftery Interval Score (lower is better)."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    below = (2.0 / alpha) * np.maximum(lo - y, 0.0)
    above = (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return float(np.mean(width + below + above))


def kupiec_pof_pvalue(breaches: np.ndarray, alpha: float = 0.10) -> float:
    """Kupiec (1995) Proportion of Failures likelihood-ratio test p-value."""
    b = np.asarray(breaches, dtype=np.int64).ravel()
    n = len(b)
    if n == 0:
        return 1.0
    x = int(b.sum())
    p_hat = np.clip(x / n, 1e-12, 1.0 - 1e-12)
    ll_null = (n - x) * math.log(1.0 - alpha) + x * math.log(alpha)
    ll_alt = (n - x) * math.log(1.0 - p_hat) + x * math.log(p_hat)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    return float(1.0 - stats.chi2.cdf(lr, df=1))


def christoffersen_ind_pvalue(breaches: np.ndarray) -> float:
    """Christoffersen (1998) Independence test p-value for VaR breach clustering."""
    b = np.asarray(breaches, dtype=np.int64).ravel()
    if len(b) < 3:
        return 1.0
    n00 = int(np.sum((b[:-1] == 0) & (b[1:] == 0)))
    n01 = int(np.sum((b[:-1] == 0) & (b[1:] == 1)))
    n10 = int(np.sum((b[:-1] == 1) & (b[1:] == 0)))
    n11 = int(np.sum((b[:-1] == 1) & (b[1:] == 1)))
    if (n00 + n01) == 0 or (n10 + n11) == 0:
        return 1.0
    pi0 = np.clip(n01 / (n00 + n01), 1e-12, 1.0 - 1e-12)
    pi1 = np.clip(n11 / (n10 + n11), 1e-12, 1.0 - 1e-12)
    pi = np.clip((n01 + n11) / (n00 + n01 + n10 + n11), 1e-12, 1.0 - 1e-12)
    ll_null = (n00 + n10) * math.log(1.0 - pi) + (n01 + n11) * math.log(pi)
    ll_alt = (
        n00 * math.log(1.0 - pi0)
        + n01 * math.log(pi0)
        + n10 * math.log(1.0 - pi1)
        + n11 * math.log(pi1)
    )
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    return float(1.0 - stats.chi2.cdf(lr, df=1))


# ---------------------------------------------------------------------------
# PyTorch Neural Architectures
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:

    class _DecoupledForecastHeads(nn.Module):
        """Shared decoupled output heads used identically across all 4 architectures.

        Outputs:
          - points:    (B, 3) -> [pred_S_next, pred_return, pred_log_volume]
          - quantiles: (B, 3) -> [q10, q50, q90] for return tail risk (monotone-sorted)
          - weight:    (B,)   -> long-only portfolio allocation w_t in [0, 1]
        """

        def __init__(self, hidden_dim: int, input_dim: int, dropout: float = 0.20) -> None:
            super().__init__()
            self.ar_skip = nn.Linear(input_dim, 3)
            self.point_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 3),
            )
            self.quantile_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 3),
            )
            self.weight_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, h: torch.Tensor, x_last: torch.Tensor) -> Dict[str, torch.Tensor]:
            points = self.ar_skip(x_last) + self.point_head(h)
            q_raw = self.quantile_head(h)
            # Enforce monotone quantiles q10 <= q50 <= q90 via softplus gaps
            q50 = q_raw[:, 1:2]
            q10 = q50 - F.softplus(q_raw[:, 0:1])
            q90 = q50 + F.softplus(q_raw[:, 2:3])
            quantiles = torch.cat([q10, q50, q90], dim=-1)
            weight = torch.sigmoid(self.weight_head(h)).squeeze(-1)
            return {
                "points": points,
                "quantiles": quantiles,
                "weight": weight,
            }

    class ANNSentimentNet(nn.Module):
        """Architecture 1: Core ANN with Volatility-Regime Gate & Linear AR Skip.

        Accepts either (B, F) tabular features or (B, L, F) sequences (reads x[:, -1, :]).
        """

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            dropout: float = 0.25,
            regime_idx: int = 0,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.regime_idx = min(max(0, regime_idx), max(0, input_dim - 1))

            self.stem = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.regime_gate = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.heads = _DecoupledForecastHeads(hidden_dim, input_dim, dropout=dropout)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            x_last = x[:, -1, :] if x.ndim == 3 else x
            h = self.stem(x_last)
            gate = self.regime_gate(x_last)
            return self.heads(h * gate, x_last)

    class BiLSTMEncoderDecoderNet(nn.Module):
        """Architecture 2: Strictly Causal Past-Window Bi-LSTM Encoder–Decoder.

        Input:  x of shape (B, L, F) containing ONLY past trading days [t-L+1, ..., t].
        Encoder: 2-layer Bidirectional LSTM over the past window.
        Decoder: Bahdanau-style attention context + 1-step LSTM Decoder -> shared heads.
        """

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            num_layers: int = 2,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.encoder = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim // 2,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.attn_score = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.decoder_cell = nn.LSTMCell(hidden_dim * 2, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)
            self.heads = _DecoupledForecastHeads(hidden_dim, input_dim, dropout=dropout)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            if x.ndim == 2:
                x = x.unsqueeze(1)
            x_last = x[:, -1, :]
            proj = self.input_proj(x)
            enc_out, _ = self.encoder(proj)  # (B, L, hidden_dim)
            attn_w = torch.softmax(self.attn_score(enc_out), dim=1)  # (B, L, 1)
            context = torch.sum(attn_w * enc_out, dim=1)  # (B, hidden_dim)
            dec_in = torch.cat([enc_out[:, -1, :], context], dim=-1)
            h_0 = enc_out[:, -1, :]
            c_0 = torch.zeros_like(h_0)
            h_dec, _ = self.decoder_cell(dec_in, (h_0, c_0))
            h_dec = self.dropout(self.norm(h_dec + context))
            return self.heads(h_dec, x_last)

    class _SinusoidalPositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 256) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.pe[:, : x.size(1), :]

    class SentimentTransformerNet(nn.Module):
        """Architecture 3: Causal Multi-Head Self-Attention Time-Series Transformer."""

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.pos_enc = _SinusoidalPositionalEncoding(hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=nhead,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(hidden_dim)
            self.heads = _DecoupledForecastHeads(hidden_dim, input_dim, dropout=dropout)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            if x.ndim == 2:
                x = x.unsqueeze(1)
            x_last = x[:, -1, :]
            seq_len = x.size(1)
            h = self.pos_enc(self.input_proj(x))
            causal_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device),
                diagonal=1,
            )
            enc = self.encoder(h, mask=causal_mask)
            h_last = self.norm(enc[:, -1, :])
            return self.heads(h_last, x_last)

    class _PureTorchSelectiveSSMBlock(nn.Module):
        """Pure-PyTorch Selective State Space Model (Mamba-Lite S6) block.

        Zero external CUDA extensions required; runs identically on CPU and GPU in O(L).
        """

        def __init__(
            self,
            d_model: int = 64,
            d_state: int = 8,
            d_conv: int = 4,
            expand: int = 1,
            dropout: float = 0.20,
        ) -> None:
            super().__init__()
            self.d_model = d_model
            self.d_inner = d_model * expand
            self.d_state = d_state
            self.d_conv = d_conv

            self.norm = nn.LayerNorm(d_model)
            self.in_proj = nn.Linear(d_model, self.d_inner * 2)
            # Causal depthwise Conv1D (padding on the left only)
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=0,
            )
            self.x_proj = nn.Linear(self.d_inner, self.d_inner + 2 * d_state)
            self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)))
            self.D = nn.Parameter(torch.ones(self.d_inner))
            self.out_proj = nn.Linear(self.d_inner, d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, L, d_model)
            residual = x
            u = self.norm(x)
            xz = self.in_proj(u)
            x_branch, z_branch = xz.chunk(2, dim=-1)

            # Strictly causal left-padded depthwise conv1d
            x_t = x_branch.transpose(1, 2)  # (B, d_inner, L)
            x_t = F.pad(x_t, (self.d_conv - 1, 0))
            x_conv = F.silu(self.conv1d(x_t).transpose(1, 2))  # (B, L, d_inner)

            # Input-dependent selective parameters (Delta, B, C)
            proj = self.x_proj(x_conv)
            delta_raw, B_seq, C_seq = torch.split(
                proj, [self.d_inner, self.d_state, self.d_state], dim=-1
            )
            delta = F.softplus(delta_raw)  # (B, L, d_inner)
            A = -torch.exp(self.A_log)  # (d_state,)

            # Sequential causal scan over L steps (fast for L <= 60)
            batch_size, seq_len, _ = x_conv.shape
            state = torch.zeros(
                batch_size, self.d_inner, self.d_state, device=x.device, dtype=x.dtype
            )
            outputs = []
            for t in range(seq_len):
                dt = delta[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
                dA = torch.exp(dt * A.view(1, 1, -1))  # (B, d_inner, d_state)
                dB = dt * B_seq[:, t, :].unsqueeze(1)  # (B, d_inner, d_state)
                xt = x_conv[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
                state = dA * state + dB * xt
                yt = torch.sum(state * C_seq[:, t, :].unsqueeze(1), dim=-1)  # (B, d_inner)
                outputs.append(yt + self.D * x_conv[:, t, :])

            y = torch.stack(outputs, dim=1)  # (B, L, d_inner)
            y = y * F.silu(z_branch)
            return residual + self.dropout(self.out_proj(y))

    class MambaLiteSentimentNet(nn.Module):
        """Architecture 4: Pure-PyTorch Selective State Space Model (Mamba-Lite S6)."""

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            d_state: int = 8,
            num_layers: int = 1,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                [
                    _PureTorchSelectiveSSMBlock(
                        d_model=hidden_dim,
                        d_state=d_state,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.heads = _DecoupledForecastHeads(hidden_dim, input_dim, dropout=dropout)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            if x.ndim == 2:
                x = x.unsqueeze(1)
            x_last = x[:, -1, :]
            h = self.input_proj(x)
            for block in self.blocks:
                h = block(h)
            h_last = self.norm(h[:, -1, :])
            return self.heads(h_last, x_last)


    class MambaFormerSentimentNet(nn.Module):
        """Architecture 5 (Flagship Hybrid): FSE-MambaFormer.

        Unifies the strongest empirical components of all 3 top-performing architectures
        into a single end-to-end strictly causal neural network (replacing external MoE):
          - Stage 1 (Mamba-Lite S6 Denoiser): Causal Depthwise Conv1D + Selective SSM
            filters high-frequency daily noise and preserves sharp tail-risk states.
          - Stage 2 (Causal Multi-Head Self-Attention): Pre-Norm Transformer Encoder
            with strict causal mask links multi-day sentiment shocks in O(1) path length.
          - Stage 3 (Volatility-Regime Gated ANN Residual + Adaptive Fusion Gate):
            Fuses the denoised sequence representation with a stable regime-gated ANN
            branch via a learnable gate beta in (0, 1) to achieve low RMSE, sharp VaR 10%,
            high Net Sharpe, and controlled portfolio turnover simultaneously.
        """

        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 64,
            d_state: int = 8,
            nhead: int = 4,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim

            # Shared causal input projection
            self.input_proj = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            # Stage 1: Selective SSM (Mamba-Lite S6) denoiser
            self.mamba_block = _PureTorchSelectiveSSMBlock(
                d_model=hidden_dim,
                d_state=d_state,
                d_conv=4,
                expand=1,
                dropout=dropout,
            )
            # Stage 2: Causal Pre-Norm Multi-Head Self-Attention
            self.pos_enc = _SinusoidalPositionalEncoding(hidden_dim)
            attn_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=nhead,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.attn_encoder = nn.TransformerEncoder(
                attn_layer, num_layers=1, enable_nested_tensor=False
            )
            self.seq_norm = nn.LayerNorm(hidden_dim)

            # Stage 3: Volatility-Regime Gated ANN residual branch + adaptive fusion
            self.ann_stem = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.ann_regime_gate = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.Sigmoid(),
            )
            self.fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            self.final_norm = nn.LayerNorm(hidden_dim)
            self.heads = _DecoupledForecastHeads(hidden_dim, input_dim, dropout=dropout)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            if x.ndim == 2:
                x = x.unsqueeze(1)
            x_last = x[:, -1, :]
            seq_len = x.size(1)

            # Stage 1: Mamba-Lite selective state denoising
            h = self.input_proj(x)
            h = self.mamba_block(h)

            # Stage 2: Causal Multi-Head Self-Attention
            h = self.pos_enc(h)
            causal_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device),
                diagonal=1,
            )
            h_attn = self.attn_encoder(h, mask=causal_mask)
            h_seq = self.seq_norm(h_attn[:, -1, :])

            # Stage 3: Regime-gated ANN residual & adaptive fusion
            h_ann = self.ann_stem(x_last) * self.ann_regime_gate(x_last)
            beta = self.fusion_gate(torch.cat([h_seq, h_ann], dim=-1))
            h_fused = self.final_norm(beta * h_seq + (1.0 - beta) * h_ann)
            return self.heads(h_fused, x_last)

    class RegimeGatedMoE(nn.Module):
        """Layer 2 Meta-Architecture: Volatility & Sentiment Regime-Gated Mixture-of-Experts.

        Learns dynamic expert weights pi_k(regime_t) >= 0, sum_k pi_k = 1 on the validation
        split with entropy regularization so no single expert collapses prematurely.
        """

        def __init__(
            self,
            regime_dim: int,
            num_experts: int,
            hidden_dim: int = 16,
            temperature: float = 1.25,
        ) -> None:
            super().__init__()
            self.regime_dim = regime_dim
            self.num_experts = num_experts
            self.temperature = temperature
            self.gate_net = nn.Sequential(
                nn.Linear(regime_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_experts),
            )

        def gate_weights(self, regime_x: torch.Tensor) -> torch.Tensor:
            logits = self.gate_net(regime_x) / self.temperature
            return torch.softmax(logits, dim=-1)

        def forward(
            self,
            regime_x: torch.Tensor,
            expert_points: torch.Tensor,
            expert_quantiles: torch.Tensor,
            expert_weights: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            """Combine K experts dynamically.

            Shapes:
              regime_x:         (B, R)
              expert_points:    (B, K, 3)
              expert_quantiles: (B, K, 3)
              expert_weights:   (B, K)
            """
            pi = self.gate_weights(regime_x)  # (B, K)
            points = torch.sum(pi.unsqueeze(-1) * expert_points, dim=1)
            quantiles = torch.sum(pi.unsqueeze(-1) * expert_quantiles, dim=1)
            weight = torch.sum(pi * expert_weights, dim=1)
            return {
                "points": points,
                "quantiles": quantiles,
                "weight": weight,
                "gate_weights": pi,
            }

    def build_model(
        arch: str,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> nn.Module:
        """Factory for all 5 supported FSE architectures."""
        _require_torch()
        key = arch.lower().strip()
        if key == "ann":
            return ANNSentimentNet(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
        if key == "bilstm":
            return BiLSTMEncoderDecoderNet(
                input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout
            )
        if key == "transformer":
            return SentimentTransformerNet(
                input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout
            )
        if key == "mamba":
            return MambaLiteSentimentNet(
                input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout
            )
        if key == "mambaformer":
            return MambaFormerSentimentNet(
                input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout
            )
        raise ValueError(
            f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_ARCHITECTURES}."
        )

    def net_of_cost_multitask_loss(
        outputs: Dict[str, torch.Tensor],
        y_points_z: torch.Tensor,
        y_ret_raw: torch.Tensor,
        tc_bps: float = 15.0,
        lambda_turnover: float = 0.25,
        point_weight: float = 1.0,
        quantile_weight: float = 0.6,
        portfolio_weight: float = 0.6,
    ) -> torch.Tensor:
        """Unified multi-task loss in standardized target space + real Net-of-Cost Sharpe.

        - Huber point loss & Pinball quantile loss operate in unit-variance z-space so
          log_volume (~18.8) never drowns out avg_return (~0.015) or S_t (~0.3).
        - 1-Step Net-of-Cost Differential Sharpe operates on real unscaled daily returns
          (y_ret_raw) with exact 15 bps/side transaction cost.
        """
        points_z = outputs["points"]
        quantiles_z = outputs["quantiles"]
        w_t = outputs["weight"]

        # 1. Decoupled point loss in z-space
        loss_point = F.huber_loss(points_z, y_points_z, delta=1.0)

        # 2. Pinball quantile loss on standardized return (column 1)
        y_ret_z = y_points_z[:, 1:2]
        q_loss = torch.tensor(0.0, device=points_z.device)
        for idx_q, tau in enumerate(QUANTILE_LEVELS):
            err = y_ret_z - quantiles_z[:, idx_q : idx_q + 1]
            q_loss = q_loss + torch.mean(torch.maximum(tau * err, (tau - 1.0) * err))

        # 3. 1-Step Net-of-Cost Differential Sharpe + Turnover penalty (real returns)
        if w_t.numel() > 1:
            dw = torch.abs(w_t[1:] - w_t[:-1])
            dw_pad = torch.cat([torch.zeros(1, device=w_t.device), dw])
        else:
            dw_pad = torch.zeros_like(w_t)
        cost = (tc_bps / 10000.0) * dw_pad
        net_ret = w_t * y_ret_raw - cost
        mean_r = torch.mean(net_ret)
        std_r = torch.sqrt(torch.var(net_ret, unbiased=False) + 1e-6)
        sharpe_loss = -(mean_r / std_r) + lambda_turnover * torch.mean(dw_pad)

        return (
            point_weight * loss_point
            + quantile_weight * q_loss
            + portfolio_weight * sharpe_loss
        )

    def _fit_causal_return_shrinkage(
        y_val_ret: np.ndarray,
        pred_val_ret: np.ndarray,
        train_mean_ret: float,
    ) -> Dict[str, float]:
        """Causal Validation Shrinkage preventing overconfident point return forecasts."""
        p = np.asarray(pred_val_ret, dtype=np.float64) - float(train_mean_ret)
        y = np.asarray(y_val_ret, dtype=np.float64) - float(train_mean_ret)
        var_p = float(np.mean(p * p))
        cov_py = float(np.mean(p * y))
        alpha = float(np.clip(cov_py / (var_p + 1e-8), 0.05, 1.0)) if var_p > 1e-10 else 0.05
        return {"alpha": alpha, "train_mean": float(train_mean_ret)}

    def train_single_ensemble(
        arch: str,
        X_train_seq: np.ndarray,
        y_train: np.ndarray,
        X_val_seq: np.ndarray,
        y_val: np.ndarray,
        n_ensemble: int = 3,
        hidden_dim: int = 64,
        dropout: float = 0.25,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 45,
        patience: int = 8,
        tc_bps: float = 15.0,
        lambda_turnover: float = 0.25,
        base_seed: int = 42,
        device: Optional[str] = None,
    ) -> Tuple[List[nn.Module], CausalScalerState, Dict[str, float], OnlineAdaptiveCQR, Dict[str, float]]:
        """Train n_ensemble seeds with strictly causal Target Scaling + Validation Shrinkage + CQR."""
        _require_torch()
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        input_dim = int(X_train_seq.shape[-1])

        # Strictly causal Target Scaler fitted ONLY on y_train
        y_scaler = CausalScalerState.fit(y_train, TARGET_NAMES, clip_value=6.0)
        y_tr_z_np = y_scaler.transform(y_train)
        y_va_z_np = y_scaler.transform(y_val)

        x_tr = torch.tensor(X_train_seq, dtype=torch.float32, device=dev)
        y_tr_z = torch.tensor(y_tr_z_np, dtype=torch.float32, device=dev)
        y_tr_ret = torch.tensor(y_train[:, 1], dtype=torch.float32, device=dev)

        x_va = torch.tensor(X_val_seq, dtype=torch.float32, device=dev)
        y_va_z = torch.tensor(y_va_z_np, dtype=torch.float32, device=dev)
        y_va_ret = torch.tensor(y_val[:, 1], dtype=torch.float32, device=dev)

        models: List[nn.Module] = []
        val_losses: List[float] = []
        val_ret_accum = np.zeros(len(X_val_seq), dtype=np.float64)
        val_q10_accum = np.zeros(len(X_val_seq), dtype=np.float64)

        for seed_idx in range(n_ensemble):
            seed = base_seed + seed_idx * 101
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = build_model(arch, input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout).to(
                dev
            )
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

            best_loss = float("inf")
            best_state = None
            wait = 0

            for _ in range(max_epochs):
                model.train()
                opt.zero_grad()
                out = model(x_tr)
                loss = net_of_cost_multitask_loss(
                    out, y_tr_z, y_tr_ret, tc_bps=tc_bps, lambda_turnover=lambda_turnover
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()

                model.eval()
                with torch.no_grad():
                    val_out = model(x_va)
                    v_loss = float(
                        net_of_cost_multitask_loss(
                            val_out, y_va_z, y_va_ret, tc_bps=tc_bps, lambda_turnover=lambda_turnover
                        ).item()
                    )
                if v_loss < best_loss - 1e-6:
                    best_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                v_out = model(x_va)
                pts_real = y_scaler.inverse_transform(v_out["points"].detach().cpu().numpy())
                q10_real = y_scaler.inverse_transform_col(
                    v_out["quantiles"][:, 0].detach().cpu().numpy(), col_idx=1
                )
                val_ret_accum += pts_real[:, 1]
                val_q10_accum += q10_real

            models.append(model.cpu())
            val_losses.append(best_loss)

        val_ret_mean = val_ret_accum / max(1, n_ensemble)
        val_q10_mean = val_q10_accum / max(1, n_ensemble)
        return_shrinkage = _fit_causal_return_shrinkage(
            y_val_ret=y_val[:, 1],
            pred_val_ret=val_ret_mean,
            train_mean_ret=float(y_scaler.mean[1]),
        )
        cqr = OnlineAdaptiveCQR(alpha_target=0.10, gamma=0.02).fit(y_val[:, 1], val_q10_mean)
        stats_info = {
            "val_loss_mean": float(np.mean(val_losses)),
            "cqr_offset_init": cqr.current_quantile_offset(),
            "return_shrinkage_alpha": return_shrinkage["alpha"],
        }
        return models, y_scaler, return_shrinkage, cqr, stats_info

    def predict_ensemble(
        models: Sequence[nn.Module],
        X_seq: np.ndarray,
        y_scaler: Optional[CausalScalerState] = None,
        return_shrinkage: Optional[Dict[str, float]] = None,
        cqr: Optional[OnlineAdaptiveCQR] = None,
        device: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Run ensemble inference, inverse-transform to real units, apply shrinkage & CQR."""
        _require_torch()
        dev = torch.device(device or "cpu")
        x_t = torch.tensor(X_seq, dtype=torch.float32, device=dev)

        pts_list, q_list, w_list = [], [], []
        for m in models:
            m = m.to(dev)
            m.eval()
            with torch.no_grad():
                out = m(x_t)
                pts_list.append(out["points"].detach().cpu().numpy())
                q_list.append(out["quantiles"].detach().cpu().numpy())
                w_list.append(out["weight"].detach().cpu().numpy())

        points_raw = np.mean(pts_list, axis=0)
        quantiles_raw = np.mean(q_list, axis=0)
        weight = np.clip(np.mean(w_list, axis=0), 0.0, 1.0)

        if y_scaler is not None:
            points = y_scaler.inverse_transform(points_raw)
            quantiles = np.column_stack(
                [
                    y_scaler.inverse_transform_col(quantiles_raw[:, 0], col_idx=1),
                    y_scaler.inverse_transform_col(quantiles_raw[:, 1], col_idx=1),
                    y_scaler.inverse_transform_col(quantiles_raw[:, 2], col_idx=1),
                ]
            )
        else:
            points = points_raw.astype(np.float64)
            quantiles = quantiles_raw.astype(np.float64)

        if return_shrinkage is not None:
            a = float(return_shrinkage.get("alpha", 1.0))
            mu = float(return_shrinkage.get("train_mean", 0.0))
            points[:, 1] = mu + a * (points[:, 1] - mu)

        # Keep predicted return within realistic HOSE daily bounds [-0.07, +0.07]
        points[:, 1] = np.clip(points[:, 1], -0.07, 0.07)
        var_10 = cqr.calibrate_lower_var(quantiles[:, 0]) if cqr is not None else quantiles[:, 0]
        return {
            "points": points,
            "quantiles": quantiles,
            "weight": weight,
            "var_10": var_10,
        }

    def fit_regime_gated_moe(
        regime_val: np.ndarray,
        expert_preds_val: Dict[str, Dict[str, np.ndarray]],
        y_val: np.ndarray,
        expert_names: Sequence[str],
        epochs: int = 80,
        lr: float = 5e-3,
        entropy_reg: float = 0.08,
        tc_bps: float = 15.0,
        lambda_turnover: float = 0.25,
        seed: int = 42,
    ) -> Tuple[RegimeGatedMoE, OnlineAdaptiveCQR, Dict[str, float]]:
        """Train RegimeGatedMoE on validation predictions using scale-balanced target loss."""
        _require_torch()
        torch.manual_seed(seed)
        np.random.seed(seed)

        names = list(expert_names)
        y_val_scaler = CausalScalerState.fit(y_val, TARGET_NAMES, clip_value=6.0)
        y_val_z = torch.tensor(y_val_scaler.transform(y_val), dtype=torch.float32)
        y_val_ret_raw = torch.tensor(y_val[:, 1], dtype=torch.float32)

        reg_t = torch.tensor(regime_val, dtype=torch.float32)
        pts_real_np = np.stack([expert_preds_val[n]["points"] for n in names], axis=1)
        q_real_np = np.stack([expert_preds_val[n]["quantiles"] for n in names], axis=1)
        w_np = np.stack([expert_preds_val[n]["weight"] for n in names], axis=1)

        # Standardize expert point & quantile predictions to match y_val_z scale
        mu = np.asarray(y_val_scaler.mean, dtype=np.float64)
        sd = np.asarray(y_val_scaler.std, dtype=np.float64)
        pts_z_t = torch.tensor((pts_real_np - mu) / sd, dtype=torch.float32)
        q_z_t = torch.tensor((q_real_np - mu[1]) / sd[1], dtype=torch.float32)
        w_t = torch.tensor(w_np, dtype=torch.float32)

        moe = RegimeGatedMoE(regime_dim=int(regime_val.shape[-1]), num_experts=len(names))
        opt = torch.optim.AdamW(moe.parameters(), lr=lr, weight_decay=1e-3)

        for _ in range(epochs):
            moe.train()
            opt.zero_grad()
            out = moe(reg_t, pts_z_t, q_z_t, w_t)
            base_loss = net_of_cost_multitask_loss(
                out, y_val_z, y_val_ret_raw, tc_bps=tc_bps, lambda_turnover=lambda_turnover
            )
            pi = out["gate_weights"]
            entropy = -torch.mean(torch.sum(pi * torch.log(pi + 1e-8), dim=-1))
            loss = base_loss - entropy_reg * entropy
            loss.backward()
            opt.step()

        moe.eval()
        with torch.no_grad():
            final_real = moe(
                reg_t,
                torch.tensor(pts_real_np, dtype=torch.float32),
                torch.tensor(q_real_np, dtype=torch.float32),
                w_t,
            )
            mean_pi = final_real["gate_weights"].mean(dim=0).numpy()
            q10_moe = final_real["quantiles"][:, 0].numpy()

        cqr = OnlineAdaptiveCQR(alpha_target=0.10, gamma=0.02).fit(y_val[:, 1], q10_moe)
        avg_gate = {name: float(mean_pi[i]) for i, name in enumerate(names)}
        return moe, cqr, avg_gate

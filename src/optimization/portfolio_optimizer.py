"""Stock-level banking portfolio optimizers integrating per-ticker sentiment and ANN sector weight.

Replaces the empty ``src/optimization/`` placeholder in ``fse-financial-sentiment-engine``.
Combines the sector-level net-of-cost allocation ``w_sector`` (from ANN Sliding-Window v4)
with ticker-level sentiment signals and liquidity filters across the 26 listed Vietnamese
bank stocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

VN_BANK_TICKERS: List[str] = [
    "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "ACB", "STB", "SHB", "HDB",
    "LPB", "TPB", "VIB", "MSB", "OCB", "SSB", "EIB", "NAB", "BVB", "SGB",
    "VBB", "KLB", "PGB", "ABB", "BAB", "PVCB",
]


@dataclass
class OptimizationConfig:
    """Configuration for stock-level banking portfolio optimization."""

    risk_aversion: float = 2.5
    tau: float = 0.05
    sentiment_view_scale: float = 0.004  # Daily expected return tilt per unit sentiment
    max_weight_per_ticker: float = 0.20
    min_adv_vnd: float = 5e9  # 5 tỷ VND/ngày minimum 20-day average traded value
    turnover_penalty: float = 0.0015  # 15 bps/side transaction cost penalty
    cov_shrinkage: float = 0.15  # Ledoit-Wolf style diagonal shrinkage toward identity
    cvar_alpha: float = 0.10  # 10% tail risk aligned with ANN CQR VaR 10%
    cvar_weight: float = 0.50


@dataclass
class PortfolioAllocation:
    """Output container for a single-day stock-level allocation."""

    weights: Dict[str, float]
    cash_weight: float
    sector_gross_exposure: float
    expected_daily_return: float
    expected_daily_vol: float
    expected_cvar_10: float
    turnover: float
    filtered_out_tickers: List[str] = field(default_factory=list)
    method: str = ""


def _shrunk_covariance(returns_df: pd.DataFrame, shrinkage: float = 0.15) -> np.ndarray:
    """Compute a positive-definite shrunk daily return covariance matrix."""
    sample_cov = returns_df.cov().fillna(0.0).to_numpy(dtype=float)
    n = sample_cov.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=float)
    avg_var = float(np.trace(sample_cov)) / max(n, 1)
    target = np.eye(n, dtype=float) * max(avg_var, 1e-8)
    cov = (1.0 - shrinkage) * sample_cov + shrinkage * target
    # Symmetrize & add tiny jitter for numerical stability
    cov = 0.5 * (cov + cov.T) + np.eye(n) * 1e-10
    return cov


def _filter_liquid_tickers(
    tickers: Sequence[str],
    adv_vnd: Optional[Dict[str, float]],
    min_adv_vnd: float,
) -> tuple[List[str], List[str]]:
    """Separate liquid investable tickers from illiquid tickers (e.g., SGB, PGB, KLB)."""
    if not adv_vnd:
        return list(tickers), []
    eligible: List[str] = []
    filtered_out: List[str] = []
    for t in tickers:
        if float(adv_vnd.get(t, 0.0)) >= min_adv_vnd:
            eligible.append(t)
        else:
            filtered_out.append(t)
    # Fallback: never return an empty universe if all fail threshold
    if not eligible and tickers:
        ranked = sorted(tickers, key=lambda x: float(adv_vnd.get(x, 0.0)), reverse=True)
        eligible = ranked[: min(5, len(ranked))]
        filtered_out = [t for t in tickers if t not in eligible]
    return eligible, filtered_out


def _empirical_cvar(returns_matrix: np.ndarray, weights: np.ndarray, alpha: float = 0.10) -> float:
    """Compute historical empirical CVaR (positive loss convention) at level alpha."""
    if returns_matrix.shape[0] == 0 or weights.size == 0:
        return 0.0
    port_rets = returns_matrix @ weights
    var_cut = np.quantile(port_rets, alpha)
    tail = port_rets[port_rets <= var_cut]
    if tail.size == 0:
        return float(max(0.0, -var_cut))
    return float(max(0.0, -np.mean(tail)))


class SentimentBlackLittermanOptimizer:
    """Black-Litterman allocator fusing market-cap priors with per-ticker sentiment views.

    Scales the resulting long-only stock weights to match the sector-level exposure
    ``sector_exposure`` predicted by ANN Sliding-Window v4 (``w_t`` in ``[0, 1]``).
    """

    def __init__(self, config: Optional[OptimizationConfig] = None) -> None:
        self.config = config or OptimizationConfig()

    def allocate(
        self,
        returns_window: pd.DataFrame,
        ticker_sentiment: Dict[str, float],
        sector_exposure: float = 1.0,
        market_caps: Optional[Dict[str, float]] = None,
        adv_vnd: Optional[Dict[str, float]] = None,
        prev_weights: Optional[Dict[str, float]] = None,
        view_confidence: Optional[Dict[str, float]] = None,
    ) -> PortfolioAllocation:
        """Compute stock-level weights summing to ``sector_exposure`` (rest in cash)."""
        sector_exposure = float(np.clip(sector_exposure, 0.0, 1.0))
        all_tickers = list(returns_window.columns)
        eligible, filtered_out = _filter_liquid_tickers(
            all_tickers, adv_vnd, self.config.min_adv_vnd
        )

        if sector_exposure <= 1e-6 or not eligible:
            prev_w = prev_weights or {}
            turnover = float(sum(abs(float(prev_w.get(t, 0.0))) for t in all_tickers))
            return PortfolioAllocation(
                weights={t: 0.0 for t in all_tickers},
                cash_weight=1.0,
                sector_gross_exposure=0.0,
                expected_daily_return=0.0,
                expected_daily_vol=0.0,
                expected_cvar_10=0.0,
                turnover=turnover,
                filtered_out_tickers=filtered_out,
                method="sentiment_black_litterman",
            )

        sub_rets = returns_window[eligible].dropna(how="all").fillna(0.0)
        n = len(eligible)
        cov = _shrunk_covariance(sub_rets, shrinkage=self.config.cov_shrinkage)

        # Market-cap prior weights (fallback to equal weights if caps unavailable)
        if market_caps:
            raw_caps = np.array([max(float(market_caps.get(t, 0.0)), 0.0) for t in eligible])
            w_mkt = raw_caps / raw_caps.sum() if raw_caps.sum() > 0 else np.ones(n) / n
        else:
            w_mkt = np.ones(n) / n

        # Implied equilibrium excess returns: pi = delta * Sigma * w_mkt
        pi = self.config.risk_aversion * (cov @ w_mkt)

        # Absolute sentiment views for tickers that have non-zero sentiment
        view_indices = [i for i, t in enumerate(eligible) if t in ticker_sentiment]
        if view_indices:
            k = len(view_indices)
            P = np.zeros((k, n), dtype=float)
            Q = np.zeros(k, dtype=float)
            omega_diag = np.zeros(k, dtype=float)
            for row, idx in enumerate(view_indices):
                t = eligible[idx]
                s_val = float(np.clip(ticker_sentiment.get(t, 0.0), -1.0, 1.0))
                conf = float(np.clip((view_confidence or {}).get(t, 0.5), 0.05, 0.99))
                P[row, idx] = 1.0
                Q[row] = pi[idx] + self.config.sentiment_view_scale * s_val
                # Higher confidence -> smaller view uncertainty
                base_var = max(float(cov[idx, idx]), 1e-6)
                omega_diag[row] = self.config.tau * base_var * ((1.0 - conf) / conf)

            tau_sigma_inv = np.linalg.pinv(self.config.tau * cov)
            omega_inv = np.diag(1.0 / np.maximum(omega_diag, 1e-10))
            posterior_prec = tau_sigma_inv + P.T @ omega_inv @ P
            posterior_cov = np.linalg.pinv(posterior_prec)
            mu_bl = posterior_cov @ (tau_sigma_inv @ pi + P.T @ omega_inv @ Q)
        else:
            mu_bl = pi

        prev_vec = np.array([float((prev_weights or {}).get(t, 0.0)) for t in eligible])
        max_w = min(self.config.max_weight_per_ticker, max(sector_exposure / max(n, 1) * 2.5, self.config.max_weight_per_ticker))
        # Ensure feasibility: n * cap >= sector_exposure
        cap = max(max_w, sector_exposure / n + 1e-4)

        def objective(w: np.ndarray) -> float:
            ret_term = float(mu_bl @ w)
            risk_term = 0.5 * self.config.risk_aversion * float(w @ cov @ w)
            turn_term = self.config.turnover_penalty * float(np.sum(np.abs(w - prev_vec)))
            return -(ret_term - risk_term - turn_term)

        w0 = np.clip(w_mkt * sector_exposure, 0.0, cap)
        if w0.sum() > 0:
            w0 = w0 * (sector_exposure / w0.sum())

        res = minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=[(0.0, cap)] * n,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - sector_exposure}],
            options={"maxiter": 300, "ftol": 1e-9},
        )
        w_opt = np.clip(res.x if res.success else w0, 0.0, cap)
        if w_opt.sum() > 0:
            w_opt = w_opt * (sector_exposure / w_opt.sum())

        full_weights = {t: 0.0 for t in all_tickers}
        for t, val in zip(eligible, w_opt):
            full_weights[t] = round(float(val), 6)

        prev_full = prev_weights or {}
        turnover = float(sum(abs(full_weights[t] - float(prev_full.get(t, 0.0))) for t in all_tickers))
        exp_ret = float(mu_bl @ w_opt)
        exp_vol = float(np.sqrt(max(float(w_opt @ cov @ w_opt), 0.0)))
        exp_cvar = _empirical_cvar(sub_rets.to_numpy(dtype=float), w_opt, self.config.cvar_alpha)

        return PortfolioAllocation(
            weights=full_weights,
            cash_weight=round(max(0.0, 1.0 - sum(full_weights.values())), 6),
            sector_gross_exposure=round(sum(full_weights.values()), 6),
            expected_daily_return=exp_ret,
            expected_daily_vol=exp_vol,
            expected_cvar_10=exp_cvar,
            turnover=turnover,
            filtered_out_tickers=filtered_out,
            method="sentiment_black_litterman",
        )


class MeanVarianceCVaROptimizer:
    """Mean-Variance + Empirical CVaR(10%) optimizer with turnover & liquidity constraints."""

    def __init__(self, config: Optional[OptimizationConfig] = None) -> None:
        self.config = config or OptimizationConfig()

    def allocate(
        self,
        returns_window: pd.DataFrame,
        ticker_sentiment: Dict[str, float],
        sector_exposure: float = 1.0,
        adv_vnd: Optional[Dict[str, float]] = None,
        prev_weights: Optional[Dict[str, float]] = None,
    ) -> PortfolioAllocation:
        sector_exposure = float(np.clip(sector_exposure, 0.0, 1.0))
        all_tickers = list(returns_window.columns)
        eligible, filtered_out = _filter_liquid_tickers(
            all_tickers, adv_vnd, self.config.min_adv_vnd
        )

        if sector_exposure <= 1e-6 or not eligible:
            prev_w = prev_weights or {}
            turnover = float(sum(abs(float(prev_w.get(t, 0.0))) for t in all_tickers))
            return PortfolioAllocation(
                weights={t: 0.0 for t in all_tickers},
                cash_weight=1.0,
                sector_gross_exposure=0.0,
                expected_daily_return=0.0,
                expected_daily_vol=0.0,
                expected_cvar_10=0.0,
                turnover=turnover,
                filtered_out_tickers=filtered_out,
                method="mean_variance_cvar",
            )

        sub_rets = returns_window[eligible].dropna(how="all").fillna(0.0)
        mat = sub_rets.to_numpy(dtype=float)
        n = len(eligible)
        cov = _shrunk_covariance(sub_rets, shrinkage=self.config.cov_shrinkage)
        hist_mu = sub_rets.mean().to_numpy(dtype=float)
        sent_tilt = np.array(
            [
                self.config.sentiment_view_scale * float(np.clip(ticker_sentiment.get(t, 0.0), -1.0, 1.0))
                for t in eligible
            ]
        )
        mu = 0.5 * hist_mu + sent_tilt
        prev_vec = np.array([float((prev_weights or {}).get(t, 0.0)) for t in eligible])
        cap = max(self.config.max_weight_per_ticker, sector_exposure / n + 1e-4)

        def objective(w: np.ndarray) -> float:
            ret_term = float(mu @ w)
            var_term = 0.5 * self.config.risk_aversion * float(w @ cov @ w)
            cvar_term = self.config.cvar_weight * _empirical_cvar(mat, w, self.config.cvar_alpha)
            turn_term = self.config.turnover_penalty * float(np.sum(np.abs(w - prev_vec)))
            return -(ret_term - var_term - cvar_term - turn_term)

        w0 = np.ones(n) * (sector_exposure / n)
        res = minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=[(0.0, cap)] * n,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - sector_exposure}],
            options={"maxiter": 300, "ftol": 1e-9},
        )
        w_opt = np.clip(res.x if res.success else w0, 0.0, cap)
        if w_opt.sum() > 0:
            w_opt = w_opt * (sector_exposure / w_opt.sum())

        full_weights = {t: 0.0 for t in all_tickers}
        for t, val in zip(eligible, w_opt):
            full_weights[t] = round(float(val), 6)

        prev_full = prev_weights or {}
        turnover = float(sum(abs(full_weights[t] - float(prev_full.get(t, 0.0))) for t in all_tickers))

        return PortfolioAllocation(
            weights=full_weights,
            cash_weight=round(max(0.0, 1.0 - sum(full_weights.values())), 6),
            sector_gross_exposure=round(sum(full_weights.values()), 6),
            expected_daily_return=float(mu @ w_opt),
            expected_daily_vol=float(np.sqrt(max(float(w_opt @ cov @ w_opt), 0.0))),
            expected_cvar_10=_empirical_cvar(mat, w_opt, self.config.cvar_alpha),
            turnover=turnover,
            filtered_out_tickers=filtered_out,
            method="mean_variance_cvar",
        )

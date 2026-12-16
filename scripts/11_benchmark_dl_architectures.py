"""Multi-Architecture Walk-Forward Benchmark, Overwrite Training & Fast Inference
for FSE Financial Sentiment Engine.

Supports two clear operational modes:
  - ``--mode train``:
      1. Runs strictly causal Walk-Forward OOS evaluation across selected models
         (ann, bilstm, transformer, mamba) + Regime-Gated MoE + Online Adaptive CQR.
      2. Trains the latest production ensemble on the most recent window and
         ATOMICALLY OVERWRITES ``checkpoints/latest/``.
      3. Exports benchmark tables + latest T+1 live forecast JSON & Markdown report.
  - ``--mode predict``:
      1. Skips training completely.
      2. Loads the latest overwritten checkpoints from ``checkpoints/latest/``.
      3. Runs fast T+1 inference on the newest crawled/merged data, updates Online
         Adaptive CQR if realized returns arrived, and writes ``live_forecast_latest.json``
         + ``live_report_latest.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.checkpoint_manager import LatestCheckpointManager
from src.models.sequence_sentiment_models import (
    CausalScalerState,
    OnlineAdaptiveCQR,
    SUPPORTED_ARCHITECTURES,
    TORCH_AVAILABLE,
    augment_sentiment_density_features,
    build_causal_sequences,
    christoffersen_ind_pvalue,
    compute_interval_score,
    kupiec_pof_pvalue,
)

if TORCH_AVAILABLE:
    import torch
    from src.models.sequence_sentiment_models import (
        fit_regime_gated_moe,
        predict_ensemble,
        train_single_ensemble,
    )


REGIME_CANDIDATES = (
    "ret_20d_vol",
    "sentiment_variance",
    "news_count",
    "liq_zscore_20d",
    "avg_range",
    "S_t",
)


def _detect_date_col(df: pd.DataFrame) -> str:
    for c in ("trade_date", "date", "Date"):
        if c in df.columns:
            return c
    raise KeyError("Dataset must contain a 'trade_date' or 'date' column.")


def _detect_sentiment_col(df: pd.DataFrame, sentiment_source: str) -> str:
    if sentiment_source == "gemini":
        for c in ("S_t_gemini", "S_gemini", "sentiment_gemini", "S_t"):
            if c in df.columns:
                return c
    else:
        for c in ("S_t_model", "S_model", "S_t", "sentiment_model", "Sentiment_NLP"):
            if c in df.columns:
                return c
    raise KeyError(f"Could not locate sentiment column for source='{sentiment_source}'.")


def prepare_supervised_frame(
    df: pd.DataFrame,
    sentiment_source: str = "model",
    news_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[str], List[str], str, str]:
    """Prepare strictly causal feature matrix and next-day regression targets.

    Returns (clean_df, feature_cols, regime_cols, date_col, sentiment_col).
    """
    date_col = _detect_date_col(df)
    sent_col = _detect_sentiment_col(df, sentiment_source)
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work = work.sort_values(date_col).reset_index(drop=True)

    # Augment causal sentiment density features (ICLR 2026)
    work = augment_sentiment_density_features(
        work, sentiment_col=sent_col, news_df=news_df, date_col=date_col
    )

    # Ensure core target columns exist
    if "avg_return" not in work.columns:
        raise KeyError("Dataset must contain 'avg_return'.")
    if "log_volume" not in work.columns:
        work["log_volume"] = 0.0

    # Add causal lags if minimal dataset is passed
    if "ret_20d_vol" not in work.columns:
        work["ret_20d_vol"] = (
            work["avg_return"].astype(float).rolling(20, min_periods=3).std().fillna(0.0)
        )
    if "S_t_lag1" not in work.columns:
        work["S_t_lag1"] = work[sent_col].astype(float).shift(1).fillna(0.0)
    if "ret_lag1" not in work.columns:
        work["ret_lag1"] = work["avg_return"].astype(float).shift(1).fillna(0.0)

    # Next-day targets (strictly shifted by -1 so row t predicts t+1)
    work["_y_S_next"] = work[sent_col].astype(float).shift(-1)
    work["_y_ret_next"] = work["avg_return"].astype(float).shift(-1)
    work["_y_vol_next"] = work["log_volume"].astype(float).shift(-1)

    exclude = {date_col, "_y_S_next", "_y_ret_next", "_y_vol_next"}
    feature_cols = [
        c
        for c in work.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(work[c])
    ]
    regime_cols = [c for c in REGIME_CANDIDATES if c in feature_cols]
    if not regime_cols:
        regime_cols = feature_cols[: min(4, len(feature_cols))]

    work[feature_cols] = work[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return work, feature_cols, regime_cols, date_col, sent_col


def compute_compact_metrics(
    y_true_ret: np.ndarray,
    pred_ret: np.ndarray,
    q10_var: np.ndarray,
    q90_hi: np.ndarray,
    weights: np.ndarray,
    tc_bps: float = 15.0,
) -> Dict[str, float]:
    """Compute the 3 core metric groups requested by the advisor & 2026 literature."""
    y = np.asarray(y_true_ret, dtype=np.float64)
    p = np.asarray(pred_ret, dtype=np.float64)
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
    lo = np.asarray(q10_var, dtype=np.float64)
    hi = np.asarray(q90_hi, dtype=np.float64)

    # Group 1: Forecast Accuracy
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    r2_oos = float(1.0 - ss_res / ss_tot)
    hit_rate = float(np.mean(np.sign(y) == np.sign(p)))

    # Group 2: Tail Risk (CQR/ACI VaR 10% + Interval Score)
    breaches = (y < lo).astype(np.int64)
    breach_rate = float(np.mean(breaches))
    kupiec_p = kupiec_pof_pvalue(breaches, alpha=0.10)
    christ_p = christoffersen_ind_pvalue(breaches)
    interval_score = compute_interval_score(y, lo, hi, alpha=0.20)

    # Group 3: Portfolio Performance (Net-of-Cost)
    dw = np.abs(np.diff(w, prepend=0.0))
    gross_r = w * y
    net_r = gross_r - (tc_bps / 10000.0) * dw
    ann_factor = math.sqrt(252.0)
    gross_sharpe = float(ann_factor * np.mean(gross_r) / (np.std(gross_r) + 1e-12))
    net_sharpe = float(ann_factor * np.mean(net_r) / (np.std(net_r) + 1e-12))
    equity = np.cumprod(1.0 + net_r)
    peak = np.maximum.accumulate(equity)
    max_dd = float(np.min((equity - peak) / (peak + 1e-12)))
    turnover = float(np.mean(dw))
    mean_w = float(np.mean(w))

    return {
        "rmse": round(rmse, 6),
        "r2_oos": round(r2_oos, 5),
        "hit_rate": round(hit_rate, 4),
        "var10_breach_rate": round(breach_rate, 4),
        "kupiec_p": round(kupiec_p, 4),
        "christoffersen_ind_p": round(christ_p, 4),
        "interval_score": round(interval_score, 6),
        "gross_sharpe": round(gross_sharpe, 4),
        "net_sharpe": round(net_sharpe, 4),
        "max_drawdown": round(max_dd, 4),
        "turnover": round(turnover, 5),
        "mean_weight": round(mean_w, 4),
    }


def _evaluate_online_aci(
    cqr_init: OnlineAdaptiveCQR,
    y_true: np.ndarray,
    q10_raw: np.ndarray,
) -> Tuple[np.ndarray, OnlineAdaptiveCQR]:
    """Run Online Adaptive CQR sequentially across OOS days without leakage."""
    cqr = OnlineAdaptiveCQR.from_dict(cqr_init.to_dict())
    var_out = np.empty(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        var_i, _ = cqr.update_online(float(y_true[i]), float(q10_raw[i]))
        var_out[i] = var_i
    return var_out, cqr


def run_train_mode(
    df: pd.DataFrame,
    architectures: Sequence[str],
    sentiment_source: str,
    checkpoint_dir: Path,
    output_dir: Path,
    seq_len: int = 20,
    train_window: int = 500,
    val_ratio: float = 0.15,
    step_size: int = 15,
    oos_days: int = 400,
    n_ensemble: int = 3,
    hidden_dim: int = 64,
    max_epochs: int = 40,
    tc_bps: float = 15.0,
    news_df: Optional[pd.DataFrame] = None,
    skip_walkforward: bool = False,
) -> Dict[str, Any]:
    """Train all architectures + Regime-Gated MoE, overwrite checkpoints/latest, and report."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for --mode train. Install with: pip install torch")

    work, feature_cols, regime_cols, date_col, sent_col = prepare_supervised_frame(
        df, sentiment_source=sentiment_source, news_df=news_df
    )
    supervised = work.dropna(subset=["_y_S_next", "_y_ret_next", "_y_vol_next"]).reset_index(
        drop=True
    )
    if len(supervised) < 40:
        raise ValueError(f"Not enough supervised rows ({len(supervised)}) to train.")

    X_all = supervised[feature_cols].to_numpy(dtype=np.float32)
    y_all = supervised[["_y_S_next", "_y_ret_next", "_y_vol_next"]].to_numpy(dtype=np.float32)
    reg_indices = [feature_cols.index(c) for c in regime_cols]

    # Adjust window sizes gracefully if dataset is shorter than default 500 + 400
    eff_oos = min(oos_days, max(10, len(supervised) // 4))
    eff_win = min(train_window, max(30, len(supervised) - eff_oos))
    eff_val = max(8, int(round(eff_win * val_ratio)))
    eff_tr = max(20, eff_win - eff_val)

    # ------------------------------------------------------------------
    # Part A: Walk-Forward OOS Benchmark across architectures + MoE
    # ------------------------------------------------------------------
    benchmark_metrics: Dict[str, Dict[str, float]] = {}
    moe_gate_history: List[np.ndarray] = []

    if not skip_walkforward and len(supervised) >= eff_win + eff_oos:
        oos_start = len(supervised) - eff_oos
        preds_store: Dict[str, Dict[str, List[np.ndarray]]] = {
            a: {"ret": [], "q10_raw": [], "q90": [], "w": [], "var_aci": []}
            for a in list(architectures) + ["moe"]
        }
        y_oos_chunks: List[np.ndarray] = []

        fold_starts = list(range(oos_start, len(supervised), step_size))
        total_folds = len(fold_starts)
        for fold_idx, cursor in enumerate(fold_starts, 1):
            t_fold = time.perf_counter()
            end_test = min(len(supervised), cursor + step_size)
            win_start = max(0, cursor - eff_win)
            tr_end = win_start + eff_tr
            va_end = cursor

            scaler = CausalScalerState.fit(X_all[win_start:tr_end], feature_cols)
            X_win_scaled = scaler.transform(X_all[win_start:end_test])
            X_win_seq = build_causal_sequences(X_win_scaled, seq_len=seq_len)

            n_tr = tr_end - win_start
            n_va = va_end - tr_end

            X_tr_s, y_tr_s = X_win_seq[:n_tr], y_all[win_start:tr_end]
            X_va_s, y_va_s = X_win_seq[n_tr : n_tr + n_va], y_all[tr_end:va_end]
            X_te_s, y_te_s = X_win_seq[n_tr + n_va :], y_all[va_end:end_test]
            y_oos_chunks.append(y_te_s[:, 1])

            expert_va_preds: Dict[str, Dict[str, np.ndarray]] = {}
            expert_te_preds: Dict[str, Dict[str, np.ndarray]] = {}

            for arch in architectures:
                models, cqr, _ = train_single_ensemble(
                    arch=arch,
                    X_train_seq=X_tr_s,
                    y_train=y_tr_s,
                    X_val_seq=X_va_s,
                    y_val=y_va_s,
                    n_ensemble=n_ensemble,
                    hidden_dim=hidden_dim,
                    max_epochs=max_epochs,
                    tc_bps=tc_bps,
                )
                va_p = predict_ensemble(models, X_va_s, cqr=cqr)
                te_p = predict_ensemble(models, X_te_s, cqr=cqr)
                var_aci, _ = _evaluate_online_aci(cqr, y_te_s[:, 1], te_p["quantiles"][:, 0])

                expert_va_preds[arch] = va_p
                expert_te_preds[arch] = te_p
                preds_store[arch]["ret"].append(te_p["points"][:, 1])
                preds_store[arch]["q10_raw"].append(te_p["quantiles"][:, 0])
                preds_store[arch]["q90"].append(te_p["quantiles"][:, 2])
                preds_store[arch]["w"].append(te_p["weight"])
                preds_store[arch]["var_aci"].append(var_aci)

            # Fit & evaluate Regime-Gated MoE on this walk-forward fold
            reg_va = X_win_scaled[n_tr : n_tr + n_va][:, reg_indices]
            reg_te = X_win_scaled[n_tr + n_va :][:, reg_indices]
            moe, moe_cqr, _ = fit_regime_gated_moe(
                regime_val=reg_va,
                expert_preds_val=expert_va_preds,
                y_val=y_va_s,
                expert_names=architectures,
                tc_bps=tc_bps,
            )
            with torch.no_grad():
                moe_out = moe(
                    torch.tensor(reg_te, dtype=torch.float32),
                    torch.tensor(
                        np.stack([expert_te_preds[a]["points"] for a in architectures], axis=1),
                        dtype=torch.float32,
                    ),
                    torch.tensor(
                        np.stack([expert_te_preds[a]["quantiles"] for a in architectures], axis=1),
                        dtype=torch.float32,
                    ),
                    torch.tensor(
                        np.stack([expert_te_preds[a]["weight"] for a in architectures], axis=1),
                        dtype=torch.float32,
                    ),
                )
            moe_pts = moe_out["points"].numpy()
            moe_q = moe_out["quantiles"].numpy()
            moe_w = moe_out["weight"].numpy()
            moe_pi = moe_out["gate_weights"].numpy()
            moe_var_aci, _ = _evaluate_online_aci(moe_cqr, y_te_s[:, 1], moe_q[:, 0])

            moe_gate_history.append(moe_pi)
            preds_store["moe"]["ret"].append(moe_pts[:, 1])
            preds_store["moe"]["q10_raw"].append(moe_q[:, 0])
            preds_store["moe"]["q90"].append(moe_q[:, 2])
            preds_store["moe"]["w"].append(moe_w)
            preds_store["moe"]["var_aci"].append(moe_var_aci)
            elapsed = time.perf_counter() - t_fold
            print(
                f"[11_benchmark] Fold {fold_idx}/{total_folds} "
                f"(rows {cursor}->{end_test}) done in {elapsed:.1f}s",
                flush=True,
            )

        y_oos = np.concatenate(y_oos_chunks)
        for name in list(architectures) + ["moe"]:
            benchmark_metrics[name] = compute_compact_metrics(
                y_true_ret=y_oos,
                pred_ret=np.concatenate(preds_store[name]["ret"]),
                q10_var=np.concatenate(preds_store[name]["var_aci"]),
                q90_hi=np.concatenate(preds_store[name]["q90"]),
                weights=np.concatenate(preds_store[name]["w"]),
                tc_bps=tc_bps,
            )
        # Buy & Hold reference
        benchmark_metrics["buy_and_hold"] = compute_compact_metrics(
            y_true_ret=y_oos,
            pred_ret=np.full_like(y_oos, float(np.mean(y_oos))),
            q10_var=np.full_like(y_oos, float(np.quantile(y_oos, 0.10))),
            q90_hi=np.full_like(y_oos, float(np.quantile(y_oos, 0.90))),
            weights=np.ones_like(y_oos),
            tc_bps=0.0,
        )

    # ------------------------------------------------------------------
    # Part B: Fit Final Latest Production Window & ATOMICALLY OVERWRITE
    # ------------------------------------------------------------------
    mgr = LatestCheckpointManager(checkpoint_dir)
    latest_start = max(0, len(supervised) - eff_win)
    n_tot = len(supervised) - latest_start
    n_va_final = max(8, int(round(n_tot * val_ratio)))
    n_tr_final = n_tot - n_va_final

    X_prod_raw = X_all[latest_start:]
    y_prod = y_all[latest_start:]
    scaler_final = CausalScalerState.fit(X_prod_raw[:n_tr_final], feature_cols)
    X_prod_scaled = scaler_final.transform(X_prod_raw)
    X_prod_seq = build_causal_sequences(X_prod_scaled, seq_len=seq_len)

    as_of_date = str(pd.Timestamp(work[date_col].iloc[-1]).date())
    final_va_preds: Dict[str, Dict[str, np.ndarray]] = {}

    for arch in architectures:
        models, cqr, train_info = train_single_ensemble(
            arch=arch,
            X_train_seq=X_prod_seq[:n_tr_final],
            y_train=y_prod[:n_tr_final],
            X_val_seq=X_prod_seq[n_tr_final:],
            y_val=y_prod[n_tr_final:],
            n_ensemble=n_ensemble,
            hidden_dim=hidden_dim,
            max_epochs=max_epochs,
            tc_bps=tc_bps,
        )
        final_va_preds[arch] = predict_ensemble(models, X_prod_seq[n_tr_final:], cqr=cqr)
        mgr.save_model_bundle(
            arch=arch,
            sentiment_source=sentiment_source,
            models=models,
            scaler=scaler_final,
            cqr=cqr,
            seq_len=seq_len,
            as_of_date=as_of_date,
            hidden_dim=hidden_dim,
            metrics={**train_info, **benchmark_metrics.get(arch, {})},
        )

    reg_va_final = X_prod_scaled[n_tr_final:][:, reg_indices]
    moe_final, moe_cqr_final, avg_gate = fit_regime_gated_moe(
        regime_val=reg_va_final,
        expert_preds_val=final_va_preds,
        y_val=y_prod[n_tr_final:],
        expert_names=architectures,
        tc_bps=tc_bps,
    )
    mgr.save_moe_bundle(
        sentiment_source=sentiment_source,
        moe=moe_final,
        cqr=moe_cqr_final,
        expert_names=architectures,
        regime_features=regime_cols,
        as_of_date=as_of_date,
        avg_gate_weights=avg_gate,
        metrics=benchmark_metrics.get("moe", {}),
    )

    # Run immediate T+1 live prediction from the freshly overwritten checkpoints
    live_payload = run_predict_mode(
        df=df,
        architectures=architectures,
        sentiment_source=sentiment_source,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        news_df=news_df,
    )

    # Save benchmark summary JSON + Markdown
    out_src_dir = output_dir / sentiment_source
    out_src_dir.mkdir(parents=True, exist_ok=True)
    bench_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sentiment_source": sentiment_source,
        "as_of_date": as_of_date,
        "seq_len": seq_len,
        "architectures": list(architectures),
        "metrics": benchmark_metrics,
        "moe_avg_gate_weights": avg_gate,
        "live_forecast": live_payload["live_forecast"],
    }
    (out_src_dir / "multimodel_benchmark.json").write_text(
        json.dumps(bench_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_benchmark_markdown(out_src_dir / "multimodel_benchmark.md", bench_payload)
    return bench_payload


def run_predict_mode(
    df: pd.DataFrame,
    architectures: Sequence[str],
    sentiment_source: str,
    checkpoint_dir: Path,
    output_dir: Path,
    news_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Fast inference mode: load latest overwritten checkpoints and generate T+1 report."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for --mode predict. Install with: pip install torch")

    mgr = LatestCheckpointManager(checkpoint_dir)
    if not mgr.has_latest_checkpoints(architectures, sentiment_source):
        raise FileNotFoundError(
            f"Missing checkpoints in {checkpoint_dir} for {architectures} ({sentiment_source}). "
            f"Please run `--mode train` first."
        )

    work, _, _, date_col, _ = prepare_supervised_frame(
        df, sentiment_source=sentiment_source, news_df=news_df
    )
    as_of_date = str(pd.Timestamp(work[date_col].iloc[-1]).date())
    target_date = str((pd.Timestamp(as_of_date) + pd.tseries.offsets.BDay(1)).date())

    per_model_live: Dict[str, Dict[str, Any]] = {}
    expert_pts_list, expert_q_list, expert_w_list = [], [], []
    last_scaled_by_name: Dict[str, float] = {}

    for arch in architectures:
        bundle = mgr.load_model_bundle(arch, sentiment_source)
        scaler: CausalScalerState = bundle["scaler"]
        seq_len: int = bundle["seq_len"]
        f_names = scaler.feature_names

        # Align columns strictly to saved feature schema
        aligned_df = work.reindex(columns=f_names, fill_value=0.0).fillna(0.0)
        X_scaled = scaler.transform(aligned_df.tail(seq_len).to_numpy(dtype=np.float32))
        X_seq = build_causal_sequences(X_scaled, seq_len=seq_len)[-1:]  # shape (1, L, F)

        if not last_scaled_by_name:
            last_scaled_by_name = {f_names[i]: float(X_scaled[-1, i]) for i in range(len(f_names))}

        pred = predict_ensemble(bundle["models"], X_seq, cqr=bundle["cqr"])
        pts = pred["points"][0]
        qs = pred["quantiles"][0]
        w_val = float(pred["weight"][0])
        var10 = float(pred["var_10"][0])

        expert_pts_list.append(pts)
        expert_q_list.append(qs)
        expert_w_list.append(w_val)
        per_model_live[arch] = {
            "pred_S_t": round(float(pts[0]), 5),
            "pred_avg_return": round(float(pts[1]), 6),
            "pred_log_volume": round(float(pts[2]), 5),
            "q10_raw": round(float(qs[0]), 6),
            "q50": round(float(qs[1]), 6),
            "q90": round(float(qs[2]), 6),
            "var_10": round(var10, 6),
            "portfolio_weight": round(w_val, 4),
            "checkpoint_trained_at": bundle["trained_at"],
            "checkpoint_as_of_date": bundle["as_of_date"],
        }

    # Combine via Regime-Gated MoE if available
    moe_live: Dict[str, Any] = {}
    if mgr.moe_path(sentiment_source).exists():
        moe_bundle = mgr.load_moe_bundle(sentiment_source)
        reg_feats = moe_bundle["regime_features"]
        reg_vec = np.array([[last_scaled_by_name.get(c, 0.0) for c in reg_feats]], dtype=np.float32)

        with torch.no_grad():
            moe_out = moe_bundle["moe"](
                torch.tensor(reg_vec, dtype=torch.float32),
                torch.tensor(np.stack(expert_pts_list, axis=0)[None, :, :], dtype=torch.float32),
                torch.tensor(np.stack(expert_q_list, axis=0)[None, :, :], dtype=torch.float32),
                torch.tensor(np.array(expert_w_list, dtype=np.float32)[None, :], dtype=torch.float32),
            )
        m_pts = moe_out["points"][0].numpy()
        m_qs = moe_out["quantiles"][0].numpy()
        m_w = float(np.clip(moe_out["weight"][0].item(), 0.0, 1.0))
        m_pi = moe_out["gate_weights"][0].numpy()
        m_var10 = float(moe_bundle["cqr"].calibrate_lower_var(np.array([m_qs[0]]))[0])
        gate_map = {
            moe_bundle["expert_names"][i]: round(float(m_pi[i]), 4)
            for i in range(len(moe_bundle["expert_names"]))
        }
        moe_live = {
            "as_of_date": as_of_date,
            "target_date": target_date,
            "model_used": "FSE-RegimeMoE",
            "pred_S_t": round(float(m_pts[0]), 5),
            "pred_avg_return": round(float(m_pts[1]), 6),
            "pred_log_volume": round(float(m_pts[2]), 5),
            "var_10": round(m_var10, 6),
            "q50": round(float(m_qs[1]), 6),
            "q90": round(float(m_qs[2]), 6),
            "portfolio_weight": round(m_w, 4),
            "regime_gate_weights": gate_map,
            "cqr_alpha_current": round(float(moe_bundle["cqr"].alpha_current), 4),
        }
    else:
        first_arch = architectures[0]
        moe_live = {
            "as_of_date": as_of_date,
            "target_date": target_date,
            "model_used": first_arch,
            **per_model_live[first_arch],
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "predict",
        "sentiment_source": sentiment_source,
        "live_forecast": moe_live,
        "per_model_forecasts": per_model_live,
    }

    out_src_dir = output_dir / sentiment_source
    out_src_dir.mkdir(parents=True, exist_ok=True)
    (out_src_dir / "live_forecast_latest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_live_report_markdown(out_src_dir / "live_report_latest.md", payload)
    return payload


def _write_benchmark_markdown(path: Path, payload: Dict[str, Any]) -> None:
    lines = [
        f"# FSE Multi-Model Walk-Forward Benchmark ({payload['sentiment_source']})",
        f"- **As-of Date:** `{payload['as_of_date']}` | **Sequence Length (L):** `{payload['seq_len']}`",
        "",
        "| Model | RMSE | R2 OOS | Hit Rate | VaR 10% Breach | Kupiec p | Interval Score | Net Sharpe | Max DD | Turnover |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in payload.get("metrics", {}).items():
        lines.append(
            f"| **{name}** | {m['rmse']:.6f} | {m['r2_oos']:.4f} | {m['hit_rate']*100:.2f}% | "
            f"{m['var10_breach_rate']*100:.2f}% | {m['kupiec_p']:.4f} | {m['interval_score']:.6f} | "
            f"{m['net_sharpe']:.3f} | {m['max_drawdown']*100:.2f}% | {m['turnover']:.4f} |"
        )
    gate = payload.get("moe_avg_gate_weights") or {}
    if gate:
        lines.extend(["", "## Regime-Gated MoE Average Expert Weights"])
        for k, v in gate.items():
            lines.append(f"- **{k}**: `{v*100:.2f}%`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_live_report_markdown(path: Path, payload: Dict[str, Any]) -> None:
    lf = payload["live_forecast"]
    lines = [
        f"# Báo cáo Dự báo T+1 — FSE Engine ({payload['sentiment_source']})",
        f"- **Ngày chốt dữ liệu (sau 14h45 ATC):** `{lf['as_of_date']}`",
        f"- **Ngày giao dịch mục tiêu (T+1):** `{lf['target_date']}`",
        f"- **Mô hình tổng hợp chính:** `{lf['model_used']}`",
        "",
        "## Tín hiệu Chính (FSE-RegimeMoE)",
        f"- **Dự báo lợi suất ngành (`avg_return`):** `{lf['pred_avg_return']*100:+.3f}%`",
        f"- **Dự báo chỉ số cảm xúc (`S_{{t+1}}`):** `{lf['pred_S_t']:+.4f}`",
        f"- **Biên rủi ro đuôi Online Adaptive CQR VaR 10%:** `{lf['var_10']*100:.3f}%`",
        f"- **Tỷ trọng phân bổ rổ ngân hàng khuyến nghị (`w_t`):** `{lf['portfolio_weight']*100:.1f}%`",
        "",
        "## Chi tiết từng Kiến trúc Thành phần",
        "| Kiến trúc | Dự báo Lợi suất | VaR 10% | Tỷ trọng w_t | Trọng số cổng MoE |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    gates = lf.get("regime_gate_weights", {})
    for arch, m in payload.get("per_model_forecasts", {}).items():
        g_str = f"{gates[arch]*100:.1f}%" if arch in gates else "-"
        lines.append(
            f"| **{arch}** | {m['pred_avg_return']*100:+.3f}% | {m['var_10']*100:.3f}% | "
            f"{m['portfolio_weight']*100:.1f}% | {g_str} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FSE Multi-Architecture Benchmark, Overwrite Train & Fast Predict"
    )
    parser.add_argument("--mode", choices=["train", "predict"], required=True)
    parser.add_argument("--models", default="ann,bilstm,transformer,mamba")
    parser.add_argument("--sentiment-source", default="model", choices=["model", "gemini"])
    parser.add_argument(
        "--data-path",
        default=str(ROOT / "data/processed/banking_with_sentiment_vietstock.parquet"),
    )
    parser.add_argument(
        "--news-path",
        default=str(ROOT / "data/processed/news_with_probs_strict_atc.parquet"),
    )
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints/latest"))
    parser.add_argument("--output-dir", default=str(ROOT / "data/processed/ann_dynamics"))
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--train-window", type=int, default=500)
    parser.add_argument("--step-size", type=int, default=15)
    parser.add_argument("--oos-days", type=int, default=400)
    parser.add_argument("--n-ensemble", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--skip-walkforward", action="store_true")
    args = parser.parse_args()

    archs = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for a in archs:
        if a not in SUPPORTED_ARCHITECTURES:
            raise ValueError(f"Unknown model '{a}'. Supported: {SUPPORTED_ARCHITECTURES}")

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Merged dataset not found: {data_path}")
    df = pd.read_parquet(data_path)

    news_df = None
    news_path = Path(args.news_path)
    if news_path.exists():
        news_df = pd.read_parquet(news_path)

    if args.mode == "train":
        res = run_train_mode(
            df=df,
            architectures=archs,
            sentiment_source=args.sentiment_source,
            checkpoint_dir=Path(args.checkpoint_dir),
            output_dir=Path(args.output_dir),
            seq_len=args.seq_len,
            train_window=args.train_window,
            step_size=args.step_size,
            oos_days=args.oos_days,
            n_ensemble=args.n_ensemble,
            hidden_dim=args.hidden_dim,
            max_epochs=args.max_epochs,
            news_df=news_df,
            skip_walkforward=args.skip_walkforward,
        )
        print(
            f"[11_benchmark] TRAIN complete | models={archs} | "
            f"overwritten checkpoints/latest | T+1 weight={res['live_forecast']['portfolio_weight']}"
        )
    else:
        res = run_predict_mode(
            df=df,
            architectures=archs,
            sentiment_source=args.sentiment_source,
            checkpoint_dir=Path(args.checkpoint_dir),
            output_dir=Path(args.output_dir),
            news_df=news_df,
        )
        lf = res["live_forecast"]
        print(
            f"[11_benchmark] PREDICT complete | target={lf['target_date']} | "
            f"pred_ret={lf['pred_avg_return']*100:+.3f}% | VaR10={lf['var_10']*100:.3f}% | "
            f"w_t={lf['portfolio_weight']*100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

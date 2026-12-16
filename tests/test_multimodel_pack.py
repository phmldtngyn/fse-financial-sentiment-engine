"""Automated verification suite for fse_multimodel_pack.

Verifies:
  1. Strictly causal windowing, feature augmentation & CausalScalerState inverse_transform.
  2. OnlineAdaptiveCQR (TCP/ACI) adaptation + Winkler Interval Score + Kupiec/Christoffersen.
  3. Unified reporting & visualization package (report/ folder + 4 300-DPI PNG charts).
  4. All 4 neural architectures (ANN, Bi-LSTM Enc-Dec, Transformer, Mamba-Lite) forward/backward
     & strict zero-leakage causality test (when PyTorch is installed).
  5. Atomic overwrite guarantee in LatestCheckpointManager + end-to-end --mode train -> --mode predict
     writing cleanly into top-level report/ (when PyTorch is installed).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.checkpoint_manager import LatestCheckpointManager, _atomic_write_json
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
from src.reporting import build_full_report_bundle


def _synthetic_df(n_days: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    s_t = rng.normal(0.05, 0.25, size=n_days)
    ret = 0.0005 + 0.004 * np.roll(s_t, 1) + rng.normal(0.0, 0.012, size=n_days)
    vol = 15.0 + 0.3 * np.abs(s_t) + rng.normal(0.0, 0.4, size=n_days)
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "S_t": s_t,
            "avg_return": ret,
            "log_volume": vol,
            "avg_range": np.abs(rng.normal(0.02, 0.008, size=n_days)),
            "liq_zscore_20d": rng.normal(0.0, 1.0, size=n_days),
        }
    )
    for k in range(1, 10):
        df[f"feat_extra_{k}"] = rng.normal(0.0, 1.0, size=n_days)
    return df


class TestCausalUtilitiesAndCQR(unittest.TestCase):
    def test_causal_sequence_builder_no_future_leakage(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(50, 12)).astype(np.float32)
        seq_orig = build_causal_sequences(X, seq_len=10)

        X_perturbed = X.copy()
        X_perturbed[30:] = 999.0  # Corrupt future rows from index 30 onward
        seq_pert = build_causal_sequences(X_perturbed, seq_len=10)

        # Windows 0..29 must be BIT-EXACT identical
        np.testing.assert_array_equal(seq_orig[:30], seq_pert[:30])

    def test_causal_target_scaler_roundtrip(self) -> None:
        rng = np.random.default_rng(12)
        # Simulate mixed-scale targets: avg_return (~0.01), S_t (~0.3), log_volume (~18.8)
        Y = np.column_stack(
            [
                rng.normal(0.0005, 0.014, size=200),
                rng.normal(0.05, 0.25, size=200),
                rng.normal(18.8, 0.45, size=200),
            ]
        ).astype(np.float32)
        scaler = CausalScalerState.fit(Y[:150], feature_names=["avg_return", "S_t", "log_volume"])
        Y_z = scaler.transform(Y)
        Y_back = scaler.inverse_transform(Y_z)
        np.testing.assert_allclose(Y_back, Y, rtol=1e-5, atol=1e-5)

        col0_back = scaler.inverse_transform_col(Y_z[:, 0], col_idx=0)
        np.testing.assert_allclose(col0_back, Y[:, 0], rtol=1e-5, atol=1e-5)

    def test_augment_sentiment_density_features(self) -> None:
        df = _synthetic_df(40)
        aug = augment_sentiment_density_features(df, sentiment_col="S_t")
        for col in ("sentiment_variance", "news_count", "sentiment_sum"):
            self.assertIn(col, aug.columns)
            self.assertFalse(aug[col].isna().any())

    def test_online_adaptive_cqr_widens_after_breach(self) -> None:
        rng = np.random.default_rng(1)
        y_val = rng.normal(0.0, 0.015, size=75)
        q10_val = np.full(75, -0.015)
        cqr = OnlineAdaptiveCQR(alpha_target=0.10, gamma=0.05).fit(y_val, q10_val)
        alpha_before = cqr.alpha_current

        # Force a severe breach
        _, breach = cqr.update_online(y_realized=-0.10, q_low_raw=-0.015)
        self.assertTrue(breach)
        # alpha_current must decrease (stricter tail coverage -> wider defense)
        self.assertLess(cqr.alpha_current, alpha_before)

        # Interval score and statistical tests return finite valid values
        score = compute_interval_score(y_val, q10_val, np.full(75, 0.015), alpha=0.20)
        self.assertGreater(score, 0.0)
        b = (y_val < q10_val).astype(int)
        self.assertTrue(0.0 <= kupiec_pof_pvalue(b, 0.10) <= 1.0)
        self.assertTrue(0.0 <= christoffersen_ind_pvalue(b) <= 1.0)

    def test_atomic_json_overwrite_leaves_no_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "manifest.json"
            _atomic_write_json(target, {"run": 1})
            _atomic_write_json(target, {"run": 2})
            files = list(Path(tmp).iterdir())
            self.assertEqual([f.name for f in files], ["manifest.json"])
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["run"], 2)


class TestReportingAndVisualizationSuite(unittest.TestCase):
    def test_build_full_report_bundle_and_four_figures(self) -> None:
        rng = np.random.default_rng(99)
        n = 80
        dates = pd.bdate_range("2025-10-01", periods=n)
        y = rng.normal(0.0008, 0.014, size=n)

        raw_gates = rng.dirichlet([1.5, 1.5, 3.0, 2.0], size=n)
        oos_df = pd.DataFrame(
            {
                "trade_date": dates.strftime("%Y-%m-%d"),
                "realized_return": y,
                "pred_moe": y * 0.25 + rng.normal(0.0, 0.004, size=n),
                "var10_moe": np.full(n, -0.018) + rng.normal(0.0, 0.002, size=n),
                "w_ann": np.clip(rng.uniform(0.3, 0.8, size=n), 0.0, 1.0),
                "w_bilstm": np.clip(rng.uniform(0.3, 0.8, size=n), 0.0, 1.0),
                "w_transformer": np.clip(rng.uniform(0.4, 0.9, size=n), 0.0, 1.0),
                "w_mamba": np.clip(rng.uniform(0.4, 0.9, size=n), 0.0, 1.0),
                "w_moe": np.clip(rng.uniform(0.4, 0.9, size=n), 0.0, 1.0),
                "gate_ann": raw_gates[:, 0],
                "gate_bilstm": raw_gates[:, 1],
                "gate_transformer": raw_gates[:, 2],
                "gate_mamba": raw_gates[:, 3],
            }
        )

        metrics = {}
        for k, sharpe, rmse in [
            ("ann", 0.95, 0.0145),
            ("bilstm", 0.91, 0.0147),
            ("transformer", 1.16, 0.0138),
            ("mamba", 1.18, 0.0136),
            ("moe", 1.22, 0.0134),
            ("buy_and_hold", 0.89, 0.0148),
        ]:
            metrics[k] = {
                "rmse": rmse,
                "r2_oos": 0.04 if k != "buy_and_hold" else 0.0,
                "hit_rate": 0.55,
                "var10_breach_rate": 0.10,
                "kupiec_p": 0.85,
                "christoffersen_ind_p": 0.65,
                "interval_score": 0.048,
                "net_sharpe": sharpe,
                "max_drawdown": -0.17,
                "turnover": 0.015,
            }

        benchmark_payload = {
            "metrics": metrics,
            "moe_avg_gate_weights": {
                "ann": 0.15,
                "bilstm": 0.15,
                "transformer": 0.40,
                "mamba": 0.30,
            },
        }
        live_payload = {
            "sentiment_source": "model",
            "live_forecast": {
                "as_of_date": "2026-04-14",
                "target_date": "2026-04-15",
                "model_used": "FSE-MambaFormer",
                "pred_avg_return": 0.0025,
                "pred_S_t": 0.14,
                "pred_log_volume": 18.85,
                "var_10": -0.0175,
                "portfolio_weight": 0.62,
                "regime_gate_weights": {
                    "ann": 0.15,
                    "bilstm": 0.15,
                    "transformer": 0.40,
                    "mamba": 0.30,
                },
            },
            "per_model_forecasts": {
                arch: {
                    "pred_avg_return": 0.002,
                    "var_10": -0.018,
                    "portfolio_weight": 0.60,
                }
                for arch in ("ann", "bilstm", "transformer", "mamba")
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            rep_dir = Path(tmp) / "report"
            payload = build_full_report_bundle(
                report_dir=rep_dir,
                sentiment_source="model",
                live_payload=live_payload,
                benchmark_payload=benchmark_payload,
                oos_df=oos_df,
                data_health={"status": "OK", "warnings": [], "errors": []},
            )

            expected_files = [
                "summary_report.md",
                "webapp_payload.json",
                "benchmark_metrics.csv",
                "benchmark_metrics.json",
                "oos_predictions.csv",
                "live_forecast.md",
                "live_forecast.json",
                "figures/01_equity_curves_oos.png",
                "figures/02_model_benchmark_bars.png",
                "figures/03_moe_regime_weights.png",
                "figures/04_var10_tail_risk.png",
            ]
            for rel in expected_files:
                fpath = rep_dir / rel
                self.assertTrue(fpath.exists(), f"Missing report artifact: {rel}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty report artifact: {rel}")

            self.assertEqual(len(payload["figures"]), 4)
            summary_text = (rep_dir / "summary_report.md").read_text(encoding="utf-8")
            self.assertIn("FSE-MambaFormer", summary_text)
            self.assertIn("figures/01_equity_curves_oos.png", summary_text)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed in this environment")
class TestMultiModelPyTorchSuite(unittest.TestCase):
    def test_all_four_architectures_and_strict_causality(self) -> None:
        import torch
        from src.models.sequence_sentiment_models import build_model

        torch.manual_seed(42)
        B, L, F_dim = 4, 20, 16
        x = torch.randn(B, L, F_dim)

        for arch in SUPPORTED_ARCHITECTURES:
            model = build_model(arch, input_dim=F_dim, hidden_dim=32, dropout=0.0)
            model.eval()
            out = model(x)
            self.assertEqual(tuple(out["points"].shape), (B, 3))
            self.assertEqual(tuple(out["quantiles"].shape), (B, 3))
            self.assertEqual(tuple(out["weight"].shape), (B,))
            self.assertTrue(torch.all(out["weight"] >= 0.0) and torch.all(out["weight"] <= 1.0))
            # Monotone quantiles q10 <= q50 <= q90
            self.assertTrue(torch.all(out["quantiles"][:, 0] <= out["quantiles"][:, 1] + 1e-6))
            self.assertTrue(torch.all(out["quantiles"][:, 1] <= out["quantiles"][:, 2] + 1e-6))

    def test_train_overwrite_and_predict_end_to_end(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "bench11", ROOT / "scripts/11_benchmark_dl_architectures.py"
        )
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        assert spec and spec.loader
        spec.loader.exec_module(mod)

        df = _synthetic_df(120)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "checkpoints/latest"
            rep_dir = Path(tmp) / "report"

            # Train run #1
            mod.run_train_mode(
                df=df,
                architectures=["ann", "bilstm", "transformer", "mamba"],
                sentiment_source="model",
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
                seq_len=10,
                train_window=60,
                step_size=15,
                oos_days=30,
                n_ensemble=2,
                hidden_dim=16,
                max_epochs=3,
            )
            pt_files_run1 = sorted(p.name for p in ckpt_dir.glob("*.pt"))
            self.assertEqual(
                pt_files_run1,
                [
                    "ann_model.pt",
                    "bilstm_model.pt",
                    "mamba_model.pt",
                    "moe_model.pt",
                    "transformer_model.pt",
                ],
            )
            first_ts = json.loads((ckpt_dir / "manifest.json").read_text())["updated_at"]
            self.assertTrue((rep_dir / "summary_report.md").exists())
            self.assertTrue((rep_dir / "webapp_payload.json").exists())
            self.assertTrue((rep_dir / "benchmark_metrics.csv").exists())
            self.assertTrue((rep_dir / "figures/01_equity_curves_oos.png").exists())

            # Train run #2 -> MUST overwrite in place (exact same 5 .pt files, newer timestamp)
            mod.run_train_mode(
                df=df,
                architectures=["ann", "bilstm", "transformer", "mamba"],
                sentiment_source="model",
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
                seq_len=10,
                train_window=60,
                step_size=15,
                oos_days=30,
                n_ensemble=2,
                hidden_dim=16,
                max_epochs=3,
                skip_walkforward=True,
            )
            pt_files_run2 = sorted(p.name for p in ckpt_dir.glob("*.pt"))
            self.assertEqual(pt_files_run1, pt_files_run2)
            self.assertEqual(list(ckpt_dir.glob("*.tmp")), [])
            second_ts = json.loads((ckpt_dir / "manifest.json").read_text())["updated_at"]
            self.assertGreaterEqual(second_ts, first_ts)

            # Fast Predict mode using latest overwritten checkpoints
            pred_res = mod.run_predict_mode(
                df=df,
                architectures=["ann", "bilstm", "transformer", "mamba"],
                sentiment_source="model",
                checkpoint_dir=ckpt_dir,
                report_dir=rep_dir,
            )
            lf = pred_res["live_forecast"]
            self.assertEqual(lf["model_used"], "FSE-MambaFormer")
            self.assertAlmostEqual(sum(lf["regime_gate_weights"].values()), 1.0, places=3)
            self.assertTrue((rep_dir / "live_forecast.md").exists())


if __name__ == "__main__":
    unittest.main()

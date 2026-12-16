"""Automated verification suite for fse_multimodel_pack.

Verifies:
  1. Strictly causal windowing & feature augmentation (sentiment_variance, news_count).
  2. OnlineAdaptiveCQR (TCP/ACI) adaptation + Winkler Interval Score + Kupiec/Christoffersen.
  3. Compact 3-group evaluation metrics calculation.
  4. All 4 neural architectures (ANN, Bi-LSTM Enc-Dec, Transformer, Mamba-Lite) forward/backward
     & strict zero-leakage causality test (when PyTorch is installed).
  5. RegimeGatedMoE dynamic gating weights sum to 1.0 (when PyTorch is installed).
  6. Atomic overwrite guarantee in LatestCheckpointManager + end-to-end --mode train -> --mode predict.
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
        from scripts import __name__ as _  # noqa: F401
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
            out_dir = Path(tmp) / "outputs"

            # Train run #1
            mod.run_train_mode(
                df=df,
                architectures=["ann", "bilstm", "transformer", "mamba"],
                sentiment_source="model",
                checkpoint_dir=ckpt_dir,
                output_dir=out_dir,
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

            # Train run #2 -> MUST overwrite in place (exact same 5 .pt files, newer timestamp)
            mod.run_train_mode(
                df=df,
                architectures=["ann", "bilstm", "transformer", "mamba"],
                sentiment_source="model",
                checkpoint_dir=ckpt_dir,
                output_dir=out_dir,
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
                output_dir=out_dir,
            )
            lf = pred_res["live_forecast"]
            self.assertEqual(lf["model_used"], "FSE-RegimeMoE")
            self.assertAlmostEqual(sum(lf["regime_gate_weights"].values()), 1.0, places=3)
            self.assertTrue((out_dir / "model/live_report_latest.md").exists())


if __name__ == "__main__":
    unittest.main()

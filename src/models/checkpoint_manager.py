"""Atomic Latest-Checkpoint Manager for FSE Financial Sentiment Engine.

Guarantees:
  - Always overwrites the previous trained bundle for each (arch, sentiment_source)
    inside ``checkpoints/latest/`` so disk usage stays bounded to a single latest version.
  - Uses write-to-temp + ``os.replace()`` (atomic overwrite on POSIX & Windows) so an
    interrupted training run can never corrupt the last known-good checkpoint.
  - Maintains a Web-App-ready ``checkpoints/latest/manifest.json`` describing every
    saved model, its last training date, feature schema, and MoE regime weights.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.models.sequence_sentiment_models import (
    CausalScalerState,
    OnlineAdaptiveCQR,
    TORCH_AVAILABLE,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    from src.models.sequence_sentiment_models import RegimeGatedMoE, build_model


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, target)


def _atomic_torch_save(target: Path, payload: Dict[str, Any]) -> None:
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required to save model checkpoints.")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)


class LatestCheckpointManager:
    """Manages strictly overwritten latest checkpoints under ``checkpoints/latest/``."""

    def __init__(self, checkpoint_dir: Path | str = "checkpoints/latest") -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.checkpoint_dir / "manifest.json"

    def model_path(self, arch: str, sentiment_source: str) -> Path:
        return self.checkpoint_dir / f"{arch.lower()}_{sentiment_source.lower()}.pt"

    def moe_path(self, sentiment_source: str) -> Path:
        return self.checkpoint_dir / f"moe_{sentiment_source.lower()}.pt"

    def load_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {"updated_at": None, "models": {}, "moe": {}}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def save_model_bundle(
        self,
        arch: str,
        sentiment_source: str,
        models: Sequence["nn.Module"],
        scaler: CausalScalerState,
        cqr: OnlineAdaptiveCQR,
        seq_len: int,
        as_of_date: str,
        y_scaler: Optional[CausalScalerState] = None,
        return_shrinkage: Optional[Dict[str, float]] = None,
        hidden_dim: int = 64,
        dropout: float = 0.25,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically overwrite the latest checkpoint for (arch, sentiment_source)."""
        target = self.model_path(arch, sentiment_source)
        now_iso = datetime.now(timezone.utc).isoformat()
        bundle = {
            "arch": arch.lower(),
            "sentiment_source": sentiment_source.lower(),
            "input_dim": len(scaler.feature_names),
            "hidden_dim": int(hidden_dim),
            "dropout": float(dropout),
            "seq_len": int(seq_len),
            "as_of_date": str(as_of_date),
            "trained_at": now_iso,
            "n_ensemble": len(models),
            "state_dicts": [
                {k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models
            ],
            "scaler": scaler.to_dict(),
            "y_scaler": y_scaler.to_dict() if y_scaler is not None else None,
            "return_shrinkage": return_shrinkage,
            "cqr": cqr.to_dict(),
            "metrics": metrics or {},
        }
        _atomic_torch_save(target, bundle)

        manifest = self.load_manifest()
        manifest["updated_at"] = now_iso
        key = f"{arch.lower()}_{sentiment_source.lower()}"
        manifest.setdefault("models", {})[key] = {
            "arch": arch.lower(),
            "sentiment_source": sentiment_source.lower(),
            "file": target.name,
            "as_of_date": str(as_of_date),
            "trained_at": now_iso,
            "seq_len": int(seq_len),
            "input_dim": len(scaler.feature_names),
            "n_ensemble": len(models),
            "cqr_alpha_current": cqr.alpha_current,
            "metrics": metrics or {},
        }
        _atomic_write_json(self.manifest_path, manifest)
        return target

    def load_model_bundle(
        self,
        arch: str,
        sentiment_source: str,
        map_location: str = "cpu",
    ) -> Dict[str, Any]:
        """Load the latest overwritten checkpoint bundle for inference."""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to load model checkpoints.")
        target = self.model_path(arch, sentiment_source)
        if not target.exists():
            raise FileNotFoundError(
                f"No trained checkpoint found at {target}. "
                f"Run `python orchestrator/run_pipeline.py --mode train` first."
            )
        bundle = torch.load(target, map_location=map_location, weights_only=False)
        models = []
        for sd in bundle["state_dicts"]:
            m = build_model(
                arch=bundle["arch"],
                input_dim=int(bundle["input_dim"]),
                hidden_dim=int(bundle.get("hidden_dim", 64)),
                dropout=float(bundle.get("dropout", 0.25)),
            )
            m.load_state_dict(sd)
            m.eval()
            models.append(m)

        return {
            "arch": bundle["arch"],
            "sentiment_source": bundle["sentiment_source"],
            "models": models,
            "scaler": CausalScalerState.from_dict(bundle["scaler"]),
            "y_scaler": CausalScalerState.from_dict(bundle["y_scaler"]) if bundle.get("y_scaler") else None,
            "return_shrinkage": bundle.get("return_shrinkage"),
            "cqr": OnlineAdaptiveCQR.from_dict(bundle["cqr"]),
            "seq_len": int(bundle["seq_len"]),
            "as_of_date": str(bundle["as_of_date"]),
            "trained_at": str(bundle["trained_at"]),
            "metrics": bundle.get("metrics", {}),
        }

    def save_moe_bundle(
        self,
        sentiment_source: str,
        moe: "RegimeGatedMoE",
        cqr: OnlineAdaptiveCQR,
        expert_names: Sequence[str],
        regime_features: Sequence[str],
        as_of_date: str,
        avg_gate_weights: Optional[Dict[str, float]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically overwrite the latest Regime-Gated MoE checkpoint."""
        target = self.moe_path(sentiment_source)
        now_iso = datetime.now(timezone.utc).isoformat()
        bundle = {
            "sentiment_source": sentiment_source.lower(),
            "expert_names": list(expert_names),
            "regime_features": list(regime_features),
            "regime_dim": len(regime_features),
            "temperature": float(moe.temperature),
            "as_of_date": str(as_of_date),
            "trained_at": now_iso,
            "state_dict": {k: v.detach().cpu() for k, v in moe.state_dict().items()},
            "cqr": cqr.to_dict(),
            "avg_gate_weights": avg_gate_weights or {},
            "metrics": metrics or {},
        }
        _atomic_torch_save(target, bundle)

        manifest = self.load_manifest()
        manifest["updated_at"] = now_iso
        manifest.setdefault("moe", {})[sentiment_source.lower()] = {
            "file": target.name,
            "expert_names": list(expert_names),
            "regime_features": list(regime_features),
            "as_of_date": str(as_of_date),
            "trained_at": now_iso,
            "avg_gate_weights": avg_gate_weights or {},
            "cqr_alpha_current": cqr.alpha_current,
            "metrics": metrics or {},
        }
        _atomic_write_json(self.manifest_path, manifest)
        return target

    def load_moe_bundle(
        self,
        sentiment_source: str,
        map_location: str = "cpu",
    ) -> Dict[str, Any]:
        """Load the latest overwritten Regime-Gated MoE bundle."""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to load MoE checkpoints.")
        target = self.moe_path(sentiment_source)
        if not target.exists():
            raise FileNotFoundError(
                f"No trained MoE checkpoint found at {target}. "
                f"Run `python orchestrator/run_pipeline.py --mode train` first."
            )
        bundle = torch.load(target, map_location=map_location, weights_only=False)
        moe = RegimeGatedMoE(
            regime_dim=int(bundle["regime_dim"]),
            num_experts=len(bundle["expert_names"]),
            temperature=float(bundle.get("temperature", 1.25)),
        )
        moe.load_state_dict(bundle["state_dict"])
        moe.eval()
        return {
            "moe": moe,
            "cqr": OnlineAdaptiveCQR.from_dict(bundle["cqr"]),
            "expert_names": list(bundle["expert_names"]),
            "regime_features": list(bundle["regime_features"]),
            "as_of_date": str(bundle["as_of_date"]),
            "trained_at": str(bundle["trained_at"]),
            "avg_gate_weights": bundle.get("avg_gate_weights", {}),
            "metrics": bundle.get("metrics", {}),
        }

    def has_latest_checkpoints(
        self,
        architectures: Sequence[str],
        sentiment_source: str,
    ) -> bool:
        return all(self.model_path(a, sentiment_source).exists() for a in architectures)

"""Web-App-Ready FastAPI Routes for FSE Multi-Model & Regime-Gated MoE Outputs.

Mount in ``api/main.py`` (or ``api/main.py``) with:
    from api.routes.multimodel import router as multimodel_router
    app.include_router(multimodel_router)

All endpoints read directly from standardized JSON files produced by
``orchestrator/run_pipeline.py --mode train`` or ``--mode predict`` so frontend
Web Apps (React / Next.js / Streamlit) stay completely decoupled from training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

ROOT = Path(__file__).resolve().parents[2]
router = APIRouter(prefix="/api/multimodel", tags=["FSE Multi-Model & WebApp"])


def _read_json_or_404(path: Path, hint: str) -> Dict[str, Any]:
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Artifact not found: {path.name}. {hint}",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/webapp-payload")
def get_webapp_payload() -> Dict[str, Any]:
    """Return the unified Web-App payload (live forecast, benchmark, checkpoints, health, ledger)."""
    return _read_json_or_404(
        ROOT / "data/processed/webapp_payload.json",
        "Run `python orchestrator/run_pipeline.py --mode train` or `--mode predict` first.",
    )


@router.get("/live")
def get_live_forecast(
    sentiment_source: str = Query("model", pattern="^(model|gemini)$"),
) -> Dict[str, Any]:
    """Return the latest T+1 FSE-RegimeMoE forecast and per-architecture breakdown."""
    return _read_json_or_404(
        ROOT / "data/processed/ann_dynamics" / sentiment_source / "live_forecast_latest.json",
        f"Run `python orchestrator/run_pipeline.py --mode predict --sentiment-source {sentiment_source}`.",
    )


@router.get("/benchmark")
def get_benchmark(
    sentiment_source: str = Query("model", pattern="^(model|gemini)$"),
) -> Dict[str, Any]:
    """Return the 4-architecture + FSE-RegimeMoE Walk-Forward OOS benchmark table."""
    return _read_json_or_404(
        ROOT / "data/processed/ann_dynamics" / sentiment_source / "multimodel_benchmark.json",
        f"Run `python orchestrator/run_pipeline.py --mode train --sentiment-source {sentiment_source}`.",
    )


@router.get("/checkpoints")
def get_checkpoints_manifest() -> Dict[str, Any]:
    """Return the manifest of currently overwritten checkpoints under checkpoints/latest/."""
    return _read_json_or_404(
        ROOT / "checkpoints/latest/manifest.json",
        "Run `python orchestrator/run_pipeline.py --mode train` to create latest checkpoints.",
    )

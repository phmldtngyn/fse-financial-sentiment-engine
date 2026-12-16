"""Web-App-Ready FastAPI Routes reading directly from top-level ``report/``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "report"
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
    """Return the single unified Web-App payload from ``report/webapp_payload.json``."""
    return _read_json_or_404(
        REPORT_DIR / "webapp_payload.json",
        "Run `python orchestrator/run_pipeline.py --mode train` or `--mode predict` first.",
    )


@router.get("/live")
def get_live_forecast() -> Dict[str, Any]:
    """Return the latest T+1 FSE-RegimeMoE forecast from ``report/live_forecast.json``."""
    return _read_json_or_404(
        REPORT_DIR / "live_forecast.json",
        "Run `python orchestrator/run_pipeline.py --mode predict` first.",
    )


@router.get("/benchmark")
def get_benchmark() -> Dict[str, Any]:
    """Return the 4-architecture + FSE-RegimeMoE OOS benchmark from ``report/benchmark_metrics.json``."""
    return _read_json_or_404(
        REPORT_DIR / "benchmark_metrics.json",
        "Run `python orchestrator/run_pipeline.py --mode train` first.",
    )


@router.get("/checkpoints")
def get_checkpoints_manifest() -> Dict[str, Any]:
    """Return the manifest of currently overwritten checkpoints under ``checkpoints/latest/``."""
    return _read_json_or_404(
        ROOT / "checkpoints/latest/manifest.json",
        "Run `python orchestrator/run_pipeline.py --mode train` first.",
    )


@router.get("/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    """Serve any generated 300-DPI PNG chart from ``report/figures/`` for the Web App."""
    safe_name = Path(filename).name
    target = REPORT_DIR / "figures" / safe_name
    if not target.exists() or target.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail=f"Figure not found: {safe_name}")
    return FileResponse(target, media_type="image/png")

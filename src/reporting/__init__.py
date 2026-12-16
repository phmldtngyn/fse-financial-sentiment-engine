"""Reporting & Visualization package for FSE Financial Sentiment Engine.

All outputs are materialized cleanly into the top-level ``report/`` directory
(peer to ``data/`` and ``checkpoints/``) rather than mixing reports into ``data/processed/``.
"""

from src.reporting.report_builder import build_full_report_bundle
from src.reporting.visualizer import generate_all_report_figures

__all__ = ["build_full_report_bundle", "generate_all_report_figures"]

# -*- coding: utf-8 -*-
"""
install_ann_addon.py (v4)
=========================
Kiểm tra tích hợp & chạy nhanh sau khi giải nén fse_ann_dynamics_v4_patch.zip.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = [
    "config/ann_dynamics.yaml", "src/models/ann_sentiment_dynamics.py",
    "src/analysis/ann_academic_metrics.py", "scripts/10_ann_sentiment_dynamics.py",
    "tests/test_ann_dynamics.py", "docs/ann_dynamics_architecture.md", "readme.md",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra cài đặt và chạy Module ANN Sliding-Window v4")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    args, extra = ap.parse_known_args()

    print("=" * 72)
    print("FSE ANN SLIDING-WINDOW ADD-ON v4 — KIỂM TRA TÍCH HỢP")
    print("=" * 72)
    missing = [f for f in REQUIRED_FILES if not (REPO_ROOT / f).exists()]
    if missing:
        print("[LỖI] Thiếu các tệp:", missing)
        return 1
    print(f"[OK] Đã xác nhận đủ {len(REQUIRED_FILES)} tệp của gói v4 đúng vị trí.")

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    if not args.skip_tests:
        print("\n[1/2] Chạy kiểm thử tự động v4 tests/test_ann_dynamics.py ...")
        rc = subprocess.call([sys.executable, str(REPO_ROOT / "tests" / "test_ann_dynamics.py")], cwd=str(REPO_ROOT), env=env)
        if rc != 0:
            return rc

    if args.run:
        print("\n[2/2] Chạy pipeline kiểm định học thuật v4 scripts/10_ann_sentiment_dynamics.py ...")
        rc = subprocess.call([sys.executable, "-m", "scripts.10_ann_sentiment_dynamics", *extra], cwd=str(REPO_ROOT), env=env)
        if rc != 0:
            return rc
        print("\n[HOÀN TẤT] Báo cáo học thuật v4 đã sẵn sàng tại: data/processed/ann_dynamics/ann_academic_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

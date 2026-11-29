# -*- coding: utf-8 -*-
"""
install_ann_addon.py
====================
Tiện ích kiểm tra sau khi giải nén gói fse_ann_dynamics_addon.zip vào thư mục gốc repo:
1. Kiểm tra đủ tệp của module mới.
2. Kiểm tra các thư viện Python cần thiết (torch/numpy/pandas/scipy/matplotlib/pyyaml).
3. Chạy unit test nhanh (tests/test_ann_dynamics.py).
4. Chạy pipeline kiểm định học thuật (scripts/10_ann_sentiment_dynamics.py) nếu truyền --run.

Ví dụ:
    python install_ann_addon.py --run
    python install_ann_addon.py --run --sentiment-source both --train-window 252 --step-size 20
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent

REQUIRED_FILES = [
    "config/ann_dynamics.yaml",
    "src/models/ann_sentiment_dynamics.py",
    "src/analysis/ann_academic_metrics.py",
    "scripts/10_ann_sentiment_dynamics.py",
    "tests/test_ann_dynamics.py",
    "docs/ann_dynamics_architecture.md",
    "readme.md",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra cài đặt và chạy Module ANN Sliding-Window")
    ap.add_argument("--run", action="store_true", help="Chạy ngay pipeline kiểm định học thuật trên dữ liệu repo")
    ap.add_argument("--skip-tests", action="store_true", help="Bỏ qua bước chạy unit test")
    args, extra = ap.parse_known_args()

    print("=" * 68)
    print("FSE ANN SLIDING-WINDOW ADD-ON — KIỂM TRA TÍCH HỢP")
    print("=" * 68)

    missing = [f for f in REQUIRED_FILES if not (REPO_ROOT / f).exists()]
    if missing:
        print("[LỖI] Thiếu các tệp sau (hãy chắc chắn đã giải nén đúng thư mục gốc repo):")
        for m in missing:
            print(f"  - {m}")
        return 1
    print(f"[OK] Đã xác nhận đủ {len(REQUIRED_FILES)} tệp của gói bổ sung đúng vị trí.")

    for pkg in ("numpy", "pandas", "scipy", "matplotlib", "yaml", "torch"):
        try:
            m = __import__(pkg)
            print(f"  [OK  ] {pkg:12s} ({getattr(m, '__version__', '?')})")
        except ImportError:
            note = "(tự dùng fallback NumPy MLP)" if pkg == "torch" else "(CẦN CÀI ĐẶT)"
            print(f"  [WARN] {pkg:12s} chưa cài {note}")

    if not args.skip_tests:
        print("\n[1/2] Chạy kiểm thử tự động tests/test_ann_dynamics.py ...")
        rc = subprocess.call([sys.executable, str(REPO_ROOT / "tests" / "test_ann_dynamics.py")], cwd=str(REPO_ROOT))
        if rc != 0:
            print("[LỖI] Unit test thất bại!")
            return rc

    if args.run:
        print("\n[2/2] Chạy pipeline kiểm định học thuật scripts/10_ann_sentiment_dynamics.py ...")
        cmd = [sys.executable, "-m", "scripts.10_ann_sentiment_dynamics", *extra]
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
        if rc != 0:
            return rc
        print("\n[HOÀN TẤT] Báo cáo học thuật đã sẵn sàng tại: data/processed/ann_dynamics/ann_academic_report.md")
    else:
        print("\nĐể chạy báo cáo học thuật trên dữ liệu repo, dùng lệnh:")
        print("  python -m scripts.10_ann_sentiment_dynamics")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Remove legacy *_v2.py files after migrating to clean canonical names."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEGACY_FILES = [
    "orchestrator/run_all_v2.py",
    "api/main_v2.py",
    "api/schemas_v2.py",
]


def main() -> int:
    removed = 0
    for rel in LEGACY_FILES:
        p = ROOT / rel
        if p.exists():
            p.unlink()
            print(f"[cleanup] Removed legacy file: {rel}")
            removed += 1
        else:
            print(f"[cleanup] Already clean (not found): {rel}")
    print(f"[cleanup] Done. Removed {removed} legacy v2 file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

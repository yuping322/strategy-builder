#!/usr/bin/env python3
"""Verify v2.0 documentation completeness and absence of legacy G5 account-skeleton instructions."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DOCS = (
    "README.md",
    "AGENTS.md",
    "docs/ARCHITECTURE_V2.md",
    "docs/MIGRATION_CHECKLIST_FROM_V1.md",
)
FORBIDDEN_LEGACY_DIRS = (
    "templates/strategy-project",
    "templates/account-skeleton",
)


def check_docs(root: Path = ROOT) -> list[str]:
    errs: list[str] = []
    for rel in REQUIRED_DOCS:
        p = root / rel
        if not p.is_file() or p.stat().st_size == 0:
            errs.append(f"Missing or empty required doc: {rel}")
    for legacy in FORBIDDEN_LEGACY_DIRS:
        if (root / legacy).exists():
            errs.append(f"Legacy overlapping template directory still exists: {legacy}")
    readme = root / "README.md"
    if readme.is_file():
        txt = readme.read_text(encoding="utf-8")
        if "strategy-evaluation" not in txt or "quant-data-platform" not in txt:
            errs.append("README.md must document upstream quant-data-platform and downstream strategy-evaluation")
    return errs


def main() -> int:
    errs = check_docs(ROOT)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[OK] Documentation and legacy-cleanup checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

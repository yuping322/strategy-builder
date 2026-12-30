#!/usr/bin/env python3
"""Verify model workspace and zero-strategy infrastructure docs and absence of legacy/strategy directories."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DOCS = (
    "README.md",
    "AGENTS.md",
    "docs/ARCHITECTURE_V2.md",
    "docs/MODEL_DEVELOPMENT_GUIDE.md",
    "docs/MIGRATION_CHECKLIST_FROM_V1.md",
)
FORBIDDEN_PATHS = (
    "research",
    "templates",
    "strategies",
    "backtest.py",
    "scripts/scaffold_strategy.py",
    "scripts/run_colab_hub_task.py",
    "scripts/check_research_projects.py",
    "scripts/check_research_invariants.py",
)


def check_docs(root: Path = ROOT) -> list[str]:
    errs: list[str] = []
    for rel in REQUIRED_DOCS:
        p = root / rel
        if not p.is_file() or p.stat().st_size == 0:
            errs.append(f"Missing or empty required doc: {rel}")
    for forbidden in FORBIDDEN_PATHS:
        cand = root / forbidden
        if cand.exists() or cand.is_symlink():
            errs.append(f"Zero-strategy freeze violated: forbidden path still exists: {forbidden}")
    for nested_dir in ("research", "templates", "strategies"):
        nested = root / "src" / "strategy_builder" / nested_dir
        if nested.exists() or nested.is_symlink():
            errs.append(
                f"Zero-strategy freeze violated: forbidden path still exists: src/strategy_builder/{nested_dir}"
            )
    readme = root / "README.md"
    if readme.is_file():
        txt = readme.read_text(encoding="utf-8")
        if "strategy-evaluation" not in txt or "quant-data-platform" not in txt:
            errs.append(
                "README.md must document upstream quant-data-platform and downstream strategy-evaluation"
            )
        if "short_alpha_admission_extensions" not in txt:
            errs.append(
                "README.md must document SAA extension package export target (short_alpha_admission_extensions)"
            )
    return errs


def main() -> int:
    errs = check_docs(ROOT)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[OK] Documentation and zero-strategy freeze checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

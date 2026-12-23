#!/usr/bin/env python3
"""Validate v2.0 5-file strategy directory layout, card.yaml contracts, and forbid legacy backtest.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from strategy_builder.contract import load_strategy_card
from strategy_builder.manifest_loader import load_factor_manifest, validate_card_against_manifest

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = ("README.md", "card.yaml", "strategy.py", "run.py")
FORBIDDEN_FILES = ("backtest.py",)


def discover_objective_dirs(root: Path = ROOT) -> list[Path]:
    research_dir = root / "research"
    if not research_dir.exists():
        return []
    return sorted(
        p
        for p in research_dir.iterdir()
        if p.is_dir() and p.name.startswith("objective_")
    )


def check_projects(
    root: Path = ROOT,
    *,
    factor_manifest_path: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    manifest = None
    if factor_manifest_path is not None:
        try:
            manifest = load_factor_manifest(factor_manifest_path)
        except (ValueError, TypeError, OSError) as exc:
            errors.append(f"factor_manifest ({factor_manifest_path}): {exc}")
            return errors
    objs = discover_objective_dirs(root)
    if not objs:
        errors.append("No active research/objective_* directories found.")
        return errors

    seen_ids: set[str] = set()
    for obj_dir in objs:
        rel = obj_dir.relative_to(root)
        for fname in REQUIRED_FILES:
            if not (obj_dir / fname).is_file():
                errors.append(f"{rel}: missing required file {fname}")
        if not (obj_dir / "tests").is_dir():
            errors.append(f"{rel}: missing required tests/ directory")
        for fname in FORBIDDEN_FILES:
            if (obj_dir / fname).exists():
                errors.append(
                    f"{rel}: forbidden legacy file {fname} present "
                    "(formal backtesting belongs exclusively to strategy-evaluation)"
                )

        card_path = obj_dir / "card.yaml"
        if card_path.is_file():
            try:
                card = load_strategy_card(card_path)
            except (ValueError, TypeError, OSError) as exc:
                errors.append(f"{rel}/card.yaml: {exc}")
                continue
            for err in card.validate():
                errors.append(f"{rel}/card.yaml: {err}")
            if card.strategy_id in seen_ids:
                errors.append(f"{rel}/card.yaml: duplicate strategy_id={card.strategy_id!r}")
            seen_ids.add(card.strategy_id)
            if manifest is not None:
                res = validate_card_against_manifest(card, manifest)
                if not res.passed:
                    for reason in res.reasons:
                        errors.append(f"{rel}/card.yaml [manifest]: {reason}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate v2.0 research strategy project structure.")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--factor-manifest", default=None)
    args = parser.parse_args(argv)

    mf = Path(args.factor_manifest) if args.factor_manifest else None
    errs = check_projects(Path(args.root), factor_manifest_path=mf)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print(f"[OK] Checked {len(discover_objective_dirs(Path(args.root)))} strategy projects cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

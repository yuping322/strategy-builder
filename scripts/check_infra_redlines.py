#!/usr/bin/env python3
"""Enforce zero-strategy freeze, cross-repo import redlines, and no hardcoded personal paths."""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_IMPORT_PREFIXES = (
    "short_alpha_admission",
    "short_alpha_admission_extensions",
    "factor_evaluation",
    "strategy_evaluation.gates",
    "strategy_evaluation.execution",
    "strategy_evaluation.ledger",
    "strategy_evaluation.passport",
)

FORBIDDEN_STRATEGY_DIRS = (
    "research",
    "templates",
    "strategies",
)

HARDCODED_PATH_RE = re.compile(r"(/Users/[A-Za-z0-9_.-]+|" + "/home/" + r"[A-Za-z0-9_.-]+/|[A-Za-z]:\\Users\\|" + "/content/" + "drive/MyDrive)")


def check_zero_strategy_freeze(root: Path = ROOT) -> list[str]:
    """Ensure strategy-builder contains zero in-repo strategies or strategy templates."""
    errors: list[str] = []
    if not (root / "src" / "strategy_builder").is_dir():
        errors.append("src/strategy_builder/ directory missing")
    for rel in FORBIDDEN_STRATEGY_DIRS:
        for candidate in (root / rel, root / "src" / "strategy_builder" / rel):
            if candidate.exists() or candidate.is_symlink():
                rel_disp = candidate.relative_to(root)
                errors.append(
                    f"Zero-strategy freeze violated: {rel_disp}/ must not exist in strategy-builder "
                    "(new strategies belong in the SAA extension package)"
                )
    return errors


def scan_ast_redlines(root: Path = ROOT) -> list[str]:
    """Scan src/strategy_builder/ and scripts/ for forbidden cross-repo imports and hardcoded paths."""
    errors: list[str] = []
    scan_dirs = [root / "src" / "strategy_builder", root / "scripts"]
    for base in scan_dirs:
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(root)
            text = py_file.read_text(encoding="utf-8").lstrip("\ufeff")
            if HARDCODED_PATH_RE.search(text):
                errors.append(f"{rel}: contains hardcoded personal/local path")
            try:
                tree = ast.parse(text, filename=str(py_file))
            except SyntaxError as exc:
                errors.append(f"{rel}:{exc.lineno or 1}: syntax error: {exc.msg}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(
                            alias.name == p or alias.name.startswith(f"{p}.")
                            for p in FORBIDDEN_IMPORT_PREFIXES
                        ):
                            errors.append(f"{rel}: forbidden cross-repo import {alias.name!r}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mod = node.module
                    if any(mod == p or mod.startswith(f"{p}.") for p in FORBIDDEN_IMPORT_PREFIXES):
                        errors.append(f"{rel}: forbidden cross-repo import from {mod!r}")
                elif isinstance(node, ast.Call):
                    fn = node.func
                    call_name = (
                        fn.id
                        if isinstance(fn, ast.Name)
                        else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    )
                    if call_name in {"__import__", "import_module"}:
                        target_arg = node.args[0] if node.args else None
                        if target_arg is None:
                            for kw in node.keywords:
                                if kw.arg == "name":
                                    target_arg = kw.value
                                    break
                        if isinstance(target_arg, ast.Constant) and isinstance(
                            target_arg.value, str
                        ):
                            mod = target_arg.value
                            if any(
                                mod == p or mod.startswith(f"{p}.")
                                for p in FORBIDDEN_IMPORT_PREFIXES
                            ):
                                errors.append(
                                    f"{rel}: forbidden dynamic cross-repo import {mod!r}"
                                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce zero-strategy freeze and AST dependency redlines."
    )
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)

    errs = check_zero_strategy_freeze(root) + scan_ast_redlines(root)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[OK] Zero-strategy freeze and AST dependency redlines passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

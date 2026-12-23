#!/usr/bin/env python3
"""Enforce cross-repo import redlines, no hardcoded personal paths, and 2-cutoff causal smoke tests."""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import sys
from pathlib import Path

from research.testing.fixtures import make_synthetic_market_panel
from strategy_builder.contract import (
    StrategyContext,
    compute_weights_sha256,
    load_strategy_card,
    validate_target_weights_frame,
)

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_IMPORT_PREFIXES = (
    "short_alpha_admission",
    "factor_evaluation",
    "strategy_evaluation.gates",
    "strategy_evaluation.execution",
    "strategy_evaluation.ledger",
    "strategy_evaluation.passport",
)

HARDCODED_PATH_RE = re.compile(r"(/Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\|/content/drive/MyDrive)")


def scan_ast_redlines(root: Path = ROOT) -> list[str]:
    """Scan research/ and src/strategy_builder/ for forbidden imports and hardcoded personal paths."""
    errors: list[str] = []
    scan_dirs = [root / "research", root / "src" / "strategy_builder", root / "templates"]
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
                    call_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    is_strategy_tree = rel.parts[0] in {"research", "templates"}
                    if call_name in {"__import__", "import_module"}:
                        target_arg = node.args[0] if node.args else None
                        if target_arg is None:
                            for kw in node.keywords:
                                if kw.arg == "name":
                                    target_arg = kw.value
                                    break
                        if isinstance(target_arg, ast.Constant) and isinstance(target_arg.value, str):
                            mod = target_arg.value
                            if any(mod == p or mod.startswith(f"{p}.") for p in FORBIDDEN_IMPORT_PREFIXES):
                                errors.append(f"{rel}: forbidden dynamic cross-repo import {mod!r}")
                        elif is_strategy_tree:
                            errors.append(
                                f"{rel}:{node.lineno}: non-literal dynamic {call_name}() is disallowed in strategy code"
                            )
                    elif is_strategy_tree and call_name in {"exec", "eval", "compile"} and (
                        isinstance(fn, ast.Name)
                        or (
                            isinstance(fn, ast.Attribute)
                            and isinstance(fn.value, ast.Name)
                            and fn.value.id in {"builtins", "__builtins__"}
                        )
                    ):
                        errors.append(
                            f"{rel}:{node.lineno}: dynamic {call_name}() call is disallowed in strategy code"
                        )
    return errors


def run_causal_smoke_invariants(root: Path = ROOT) -> list[str]:
    """Run 0-seed determinism and 2-cutoff causal consistency on every active objective_* strategy."""
    errors: list[str] = []
    research_dir = root / "research"
    if not research_dir.exists():
        return ["research/ directory missing"]

    panel = make_synthetic_market_panel(n_days=100, n_symbols=18, seed=42)
    all_dates = sorted(panel["date"].unique())
    cutoffs = (all_dates[65], all_dates[82])

    for obj_dir in sorted(p for p in research_dir.iterdir() if p.is_dir() and p.name.startswith("objective_")):
        card_path = obj_dir / "card.yaml"
        if not card_path.is_file():
            continue
        try:
            card = load_strategy_card(card_path)
        except (ValueError, TypeError, OSError) as exc:
            errors.append(f"{obj_dir.name}/card.yaml: {exc}")
            continue
        mod_name = f"research.{obj_dir.name}.strategy"
        try:
            mod = importlib.import_module(mod_name)
            build_fn = mod.build_weights
        except Exception as exc:
            errors.append(f"{obj_dir.name}: failed to import build_weights ({exc})")
            continue

        for preset in card.presets:
            ctx1 = StrategyContext(
                market_data=panel.copy(),
                as_of=all_dates[-1],
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            ctx2 = StrategyContext(
                market_data=panel.copy(),
                as_of=all_dates[-1],
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            w1, errs1 = validate_target_weights_frame(build_fn(ctx1))
            if errs1:
                errors.append(f"{obj_dir.name}[{preset.name}]: invalid weights: {errs1}")
                continue
            w2, _ = validate_target_weights_frame(build_fn(ctx2))
            if compute_weights_sha256(w1) != compute_weights_sha256(w2):
                errors.append(f"{obj_dir.name}[{preset.name}]: non-deterministic output at seed=0")
                continue

            for cutoff in cutoffs:
                trunc = panel[panel["date"] <= cutoff].copy()
                wt, errst = validate_target_weights_frame(
                    build_fn(
                        StrategyContext(
                            market_data=trunc,
                            as_of=cutoff,
                            preset_params=dict(preset.params),
                            card=card,
                            seed=0,
                        )
                    )
                )
                if errst:
                    errors.append(
                        f"{obj_dir.name}[{preset.name}] cutoff={cutoff}: invalid truncated weights: {errst}"
                    )
                    break
                ref_slice = w1[w1["date"] <= cutoff].copy()
                if compute_weights_sha256(wt) != compute_weights_sha256(ref_slice):
                    errors.append(
                        f"{obj_dir.name}[{preset.name}]: CAUSALITY LEAKAGE detected at cutoff={cutoff}"
                    )
                    break
                w_asof, errs_asof = validate_target_weights_frame(
                    build_fn(
                        StrategyContext(
                            market_data=panel.copy(),
                            as_of=cutoff,
                            preset_params=dict(preset.params),
                            card=card,
                            seed=0,
                        )
                    )
                )
                if errs_asof or compute_weights_sha256(w_asof) != compute_weights_sha256(ref_slice):
                    errors.append(
                        f"{obj_dir.name}[{preset.name}]: ctx.as_of PIT LEAKAGE detected at cutoff={cutoff}"
                    )
                    break

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check AST redlines and causal invariants.")
    parser.add_argument("--root", default=str(ROOT))
    args = parser.parse_args(argv)
    root = Path(args.root)

    errs = scan_ast_redlines(root) + run_causal_smoke_invariants(root)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[OK] All AST dependency redlines, determinism, and 2-cutoff causal invariants passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

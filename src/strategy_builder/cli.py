"""CLI entrypoint for `strategy-builder` (validate / build / submit / export-saa / doctor)."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from strategy_builder.contract import StrategyContext, load_strategy_card
from strategy_builder.eval_bridge import run_strategy_eval_check
from strategy_builder.manifest_loader import load_factor_manifest, validate_card_against_manifest
from strategy_builder.qdata_bridge import (
    ENV_QDATA_ROOT,
    QDataLakeError,
    _resolve_table_dir,
    load_qdata_market_panel,
)
from strategy_builder.saa_exporter import export_saa_package, verify_zero_external_dependencies
from strategy_builder.weight_exporter import export_target_weights


def _load_callable(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError(f"Expected 'module.path:callable', got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    if not mod_name or not attr_name:
        raise ValueError(f"Expected 'module.path:callable', got {spec!r}")
    obj: Any = importlib.import_module(mod_name)
    for part in attr_name.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec!r} is not callable")
    return obj


def run_doctor(*, repo_root: Path, qdata_root: str | None = None) -> dict[str, object]:
    """Run environment, data-lake, and research-strategy health diagnostics."""
    resolved_qdata = qdata_root or os.environ.get(ENV_QDATA_ROOT)
    qdata_info: dict[str, object] = {"configured": bool(resolved_qdata), "root": resolved_qdata}
    if resolved_qdata:
        root_p = Path(resolved_qdata)
        for tbl in ("stock_daily", "adj_factor", "etf_hist"):
            try:
                loc = _resolve_table_dir(root_p, tbl)
                qdata_info[tbl] = {"ok": True, "path": str(loc)}
            except QDataLakeError as exc:
                qdata_info[tbl] = {"ok": False, "error": str(exc)}

    se_installed = importlib.util.find_spec("strategy_evaluation") is not None
    strategies: list[dict[str, object]] = []
    ok = True
    research_dir = repo_root / "research"
    repo_errors: list[str] = []
    if not research_dir.is_dir():
        ok = False
        repo_errors.append(f"research directory not found under {repo_root}")
    else:
        for obj_dir in sorted(
            p for p in research_dir.iterdir() if p.is_dir() and p.name.startswith("objective_")
        ):
            card_path = obj_dir / "card.yaml"
            strat_path = obj_dir / "strategy.py"
            item: dict[str, object] = {"objective": obj_dir.name}
            if card_path.is_file():
                try:
                    card = load_strategy_card(card_path)
                    card_errs = card.validate()
                    item["strategy_id"] = card.strategy_id
                except (ValueError, TypeError, OSError) as exc:
                    card_errs = [str(exc)]
                item["card_valid"] = len(card_errs) == 0
                item["card_errors"] = card_errs
                if card_errs:
                    ok = False
            else:
                item["card_valid"] = False
                item["card_errors"] = ["card.yaml missing"]
                ok = False
            if strat_path.is_file():
                try:
                    dep_errs = verify_zero_external_dependencies(
                        strat_path.read_text(encoding="utf-8-sig"), filename=str(strat_path)
                    )
                except (OSError, UnicodeDecodeError) as exc:
                    dep_errs = [str(exc)]
                item["saa_zero_dep_ready"] = len(dep_errs) == 0
                item["saa_dep_errors"] = dep_errs
                if dep_errs:
                    ok = False
            else:
                item["saa_zero_dep_ready"] = False
                item["saa_dep_errors"] = ["strategy.py missing"]
                ok = False
            strategies.append(item)

    result: dict[str, object] = {
        "healthy": ok,
        "python": sys.version.split()[0],
        "strategy_evaluation_installed": se_installed,
        "qdata": qdata_info,
        "strategies": strategies,
    }
    if repo_errors:
        result["repo_errors"] = repo_errors
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strategy-builder",
        description="L2a Strategy Construction Layer CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate card.yaml and optional factor manifest.")
    p_val.add_argument("--card", required=True)
    p_val.add_argument("--factor-manifest", default=None)

    p_build = sub.add_parser(
        "build", help="Run a strategy entrypoint locally and export weights Parquet."
    )
    p_build.add_argument("--entrypoint", required=True)
    p_build.add_argument("--card", required=True)
    p_build.add_argument("--qdata-root", required=True)
    p_build.add_argument("--table", default="stock_daily")
    p_build.add_argument("--start-date", default=None)
    p_build.add_argument("--end-date", default=None)
    p_build.add_argument("--preset", default=None)
    p_build.add_argument("--no-adj-factor", action="store_true")
    p_build.add_argument("--output-dir", default="out/weights")

    p_sub = sub.add_parser("submit", help="Submit strategy entrypoint to strategy-evaluation check.")
    p_sub.add_argument("--entrypoint", required=True)
    p_sub.add_argument("--card", required=True)
    p_sub.add_argument("--qdata-root", required=True)
    p_sub.add_argument("--start-date", default=None)
    p_sub.add_argument("--end-date", default=None)
    p_sub.add_argument(
        "--benchmark",
        default=None,
        help="Optional v0.3.3 benchmark override (e.g. CSI300, CSI500, CSI800, CSI1000, CSI1800).",
    )
    p_sub.add_argument("--factor-manifest", default=None)
    p_sub.add_argument("--bundle-dir", default=None)
    p_sub.add_argument(
        "--ortho-scope", default="incremental", choices=("incremental", "standalone_new_track")
    )
    p_sub.add_argument("--output-dir", default="artifacts/strategy_eval")
    p_sub.add_argument("--ledger-path", default="var/strategy_eval/trial_ledger.jsonl")
    p_sub.add_argument("--timeout", type=float, default=1800.0)

    p_saa = sub.add_parser(
        "export-saa",
        help="Export a PASS strategy into a zero-dependency SAA handover bundle.",
    )
    p_saa.add_argument("--strategy", required=True, help="Path to strategy.py")
    p_saa.add_argument("--card", required=True, help="Path to card.yaml")
    p_saa.add_argument("--passport", required=True, help="Path to <strategy_id>_passport.json")
    p_saa.add_argument(
        "--preset", default=None, help="Approved preset name (defaults to first approved preset)"
    )
    p_saa.add_argument(
        "--output-dir",
        default="out/saa_handover",
        help="Output directory mirroring SAA repo layout",
    )
    p_saa.add_argument("--data-window", default="unspecified", help="Evaluated date range string")
    p_saa.add_argument("--trial-ledger-hash", default="unlinked", help="TrialLedger SHA-256 hash")
    p_saa.add_argument(
        "--allow-draft",
        action="store_true",
        help="Allow dry-run export even when passport verdict != PASS (marks DRAFT_NOT_ADMITTED).",
    )

    p_doc = sub.add_parser("doctor", help="Run environment, qdata, and strategy health diagnostics.")
    p_doc.add_argument("--repo-root", default=".")
    p_doc.add_argument("--qdata-root", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "validate":
        try:
            card = load_strategy_card(args.card)
            errs = card.validate()
            if args.factor_manifest:
                mf = load_factor_manifest(args.factor_manifest)
                res = validate_card_against_manifest(card, mf)
                if not res.passed:
                    errs.extend(res.reasons)
        except (ValueError, TypeError, OSError) as exc:
            print(json.dumps({"valid": False, "errors": [str(exc)]}, ensure_ascii=False), file=sys.stderr)
            return 2
        print(
            json.dumps(
                {"strategy_id": card.strategy_id, "valid": len(errs) == 0, "errors": errs},
                ensure_ascii=False,
            )
        )
        return 0 if not errs else 2

    if args.command == "build":
        try:
            card = load_strategy_card(args.card)
            errs = card.validate()
            if errs:
                print(json.dumps({"valid": False, "errors": errs}, ensure_ascii=False), file=sys.stderr)
                return 2
            preset = card.get_preset(args.preset)
            panel = load_qdata_market_panel(
                args.qdata_root,
                table_name=args.table,
                start_date=args.start_date,
                end_date=args.end_date,
                apply_adj_factor=not args.no_adj_factor,
            )
            builder = _load_callable(args.entrypoint)
            ctx = StrategyContext(
                market_data=panel,
                as_of=panel["date"].max() if not panel.empty else None,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            weights = builder(ctx)
            art = export_target_weights(
                weights,
                strategy_id=card.strategy_id,
                preset_name=preset.name,
                output_dir=Path(args.output_dir),
            )
        except (QDataLakeError, ValueError, KeyError, TypeError, AttributeError, ImportError, OSError) as exc:
            print(json.dumps({"built": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "strategy_id": art.strategy_id,
                    "preset": art.preset_name,
                    "parquet_path": str(art.parquet_path),
                    "weights_sha256": art.weights_sha256,
                    "row_count": art.row_count,
                    "date_count": art.date_count,
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "submit":
        try:
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                raise ValueError(f"timeout must be a positive finite number, got {args.timeout!r}")
            proc = run_strategy_eval_check(
                entrypoint=args.entrypoint,
                card_path=args.card,
                qdata_root=args.qdata_root,
                start_date=args.start_date,
                end_date=args.end_date,
                benchmark=args.benchmark,
                factor_manifest=args.factor_manifest,
                bundle_dir=args.bundle_dir,
                ortho_scope=args.ortho_scope,
                output_dir=args.output_dir,
                ledger_path=args.ledger_path,
                timeout_seconds=args.timeout,
            )
        except (ValueError, subprocess.TimeoutExpired, OSError) as exc:
            print(json.dumps({"submitted": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 2
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        return proc.returncode

    if args.command == "export-saa":
        try:
            export_res = export_saa_package(
                strategy_path=args.strategy,
                card_path=args.card,
                passport_path=args.passport,
                output_dir=args.output_dir,
                preset=args.preset,
                data_window=args.data_window,
                trial_ledger_hash=args.trial_ledger_hash,
                allow_draft=args.allow_draft,
            )
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            print(
                json.dumps({"exported": False, "error": str(exc)}, ensure_ascii=False),
                file=sys.stderr,
            )
            return 2
        print(
            json.dumps(
                {
                    "exported": True,
                    "strategy_id": export_res.strategy_id,
                    "preset": export_res.preset,
                    "verdict": export_res.verdict,
                    "logic_sha256": export_res.logic_sha256,
                    "weights_sha256": export_res.weights_sha256,
                    "strategy_module_path": str(export_res.strategy_module_path),
                    "evidence_json_path": str(export_res.evidence_json_path),
                    "profile_module_path": str(export_res.profile_module_path),
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "doctor":
        report = run_doctor(repo_root=Path(args.repo_root), qdata_root=args.qdata_root)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["healthy"] else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())

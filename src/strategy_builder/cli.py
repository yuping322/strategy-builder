"""CLI entrypoint for `strategy-builder` (validate / build / submit / export-saa / doctor)."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from strategy_builder._qdata_snapshot import open_snapshot, publication
from strategy_builder.contract import StrategyContext, load_strategy_card
from strategy_builder.eval_bridge import run_strategy_eval_check
from strategy_builder.manifest_loader import load_factor_manifest, validate_card_against_manifest
from strategy_builder.qdata_bridge import (
    QDataLakeError,
    _resolve_table_dir,
    load_flat_market_panel,
    load_qdata_market_panel,
    resolve_qdata_root,
)
from strategy_builder.saa_exporter import export_saa_package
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
    """Run environment, data-lake, and zero-strategy frozen-infrastructure health diagnostics."""
    resolved_qdata_path = resolve_qdata_root(qdata_root)
    resolved_qdata = str(resolved_qdata_path) if resolved_qdata_path else None
    qdata_info: dict[str, object] = {"configured": bool(resolved_qdata), "root": resolved_qdata}
    ok = True
    if resolved_qdata:
        root_p = Path(resolved_qdata)
        client = None
        if not root_p.is_dir():
            ok = False
            qdata_info["error"] = f"qdata root directory does not exist: {root_p}"
        else:
            try:
                manifest = publication(root_p)
                client = open_snapshot(manifest) if manifest else None
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                ok = False
                qdata_info["error"] = str(exc)
        for tbl in ("stock_daily", "adj_factor", "etf_hist"):
            try:
                if not ok:
                    break
                if client is not None:
                    sid = client.resolved_snapshot_id
                    qdata_info["snapshot_id"] = sid
                    qdata_info[tbl] = {"ok": bool(client.catalog.snapshot_partitions(sid, tbl))}
                    continue
                loc = _resolve_table_dir(root_p, tbl)
                qdata_info[tbl] = {"ok": True, "path": str(loc)}
            except (QDataLakeError, KeyError, ValueError, RuntimeError, OSError) as exc:
                qdata_info[tbl] = {"ok": False, "error": str(exc)}

    se_installed = importlib.util.find_spec("strategy_evaluation") is not None
    repo_errors: list[str] = []
    if not (repo_root / "src" / "strategy_builder").is_dir():
        ok = False
        repo_errors.append(f"src/strategy_builder directory not found under {repo_root}")

    zero_strategy_verified = True
    for forbidden in ("research", "templates", "strategies"):
        for candidate in (repo_root / forbidden, repo_root / "src" / "strategy_builder" / forbidden):
            if candidate.exists() or candidate.is_symlink():
                ok = False
                zero_strategy_verified = False
                rel_disp = candidate.relative_to(repo_root)
                repo_errors.append(
                    f"zero-strategy freeze violated: {rel_disp}/ must not exist under {repo_root}"
                )

    from strategy_builder.isolation import backend
    result: dict[str, object] = {
        "workspace_backend": backend(),
        "workspace_version": "3.0",
        "healthy": ok,
        "mode": "frozen_zero_strategy_infra",
        "zero_strategy_verified": zero_strategy_verified,
        "python": sys.version.split()[0],
        "strategy_evaluation_installed": se_installed,
        "qdata": qdata_info,
        "strategies": [],
    }
    if repo_errors:
        result["repo_errors"] = repo_errors
    return result

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strategy-builder",
        description="SB 3.0 · use init --help for external model workspaces.",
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
    p_build_src = p_build.add_mutually_exclusive_group(required=False)
    p_build_src.add_argument(
        "--qdata-root",
        default=None,
        help="Default qdata lake root (defaults to QDATA_ROOT / QDATA_MARKET_DATA_DIR).",
    )
    p_build_src.add_argument(
        "--market-data",
        default=None,
        help="Optional fallback flat Parquet/CSV market panel path.",
    )
    p_build.add_argument("--table", default="stock_daily")
    p_build.add_argument("--start-date", default=None)
    p_build.add_argument("--end-date", default=None)
    p_build.add_argument("--preset", default=None)
    p_build.add_argument("--no-adj-factor", action="store_true")
    p_build.add_argument("--output-dir", default="out/weights")

    p_sub = sub.add_parser("submit", help="Submit strategy entrypoint to strategy-evaluation check.")
    p_sub.add_argument("--entrypoint", required=True)
    p_sub.add_argument("--card", required=True)
    p_sub_src = p_sub.add_mutually_exclusive_group(required=False)
    p_sub_src.add_argument(
        "--qdata-root",
        default=None,
        help="Default qdata lake root (defaults to QDATA_ROOT / QDATA_MARKET_DATA_DIR).",
    )
    p_sub_src.add_argument(
        "--market-data",
        default=None,
        help="Optional fallback flat Parquet/CSV market panel path.",
    )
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

    p_doc = sub.add_parser("doctor", help="Run environment, qdata, and zero-strategy infrastructure health diagnostics.")
    p_doc.add_argument("--repo-root", default=".")
    p_doc.add_argument("--qdata-root", default=None)
    from strategy_builder.commands import COMMANDS

    parser.epilog = "Workspace commands (--workspace DIR): " + " ".join(COMMANDS)
    return parser


def main(argv: list[str] | None = None) -> int:
    from strategy_builder import commands

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in commands.COMMANDS and (
        argv[0] not in ("validate", "build", "submit", "export-saa")
        or any(s == "--workspace" or s.startswith("--workspace=") for s in argv)
    ):
        return commands.main(argv)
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
            if args.market_data:
                panel = load_flat_market_panel(
                    args.market_data,
                    start_date=args.start_date,
                    end_date=args.end_date,
                )
            else:
                panel = load_qdata_market_panel(
                    args.qdata_root,
                    table_name=args.table,
                    start_date=args.start_date,
                    end_date=args.end_date,
                    apply_adj_factor=not args.no_adj_factor,
                )
            builder = _load_callable(args.entrypoint)
            as_of_ts = (
                panel["date"].max()
                if (not panel.empty and "date" in panel.columns and panel["date"].notna().any())
                else None
            )
            ctx = StrategyContext(
                market_data=panel,
                as_of=as_of_ts,
                preset_params=dict(preset.params),
                card=card,
                seed=0,
            )
            weights = builder(ctx)
            valid_dates = (
                panel["date"]
                if (not panel.empty and "date" in panel.columns and panel["date"].notna().any())
                else None
            )
            art = export_target_weights(
                weights,
                strategy_id=card.strategy_id,
                preset_name=preset.name,
                output_dir=Path(args.output_dir),
                max_single_stock_weight=card.max_single_stock_weight,
                valid_dates=valid_dates,
            )
        except (QDataLakeError, ValueError, KeyError, TypeError, AttributeError, ImportError, OSError, RuntimeError) as exc:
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
                market_data_path=args.market_data,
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

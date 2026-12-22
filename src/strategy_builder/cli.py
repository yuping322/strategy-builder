"""CLI entrypoint for `strategy-builder` (validate / build / submit)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from strategy_builder.contract import StrategyContext, load_strategy_card
from strategy_builder.eval_bridge import run_strategy_eval_check
from strategy_builder.manifest_loader import load_factor_manifest, validate_card_against_manifest
from strategy_builder.qdata_bridge import load_qdata_market_panel
from strategy_builder.weight_exporter import export_target_weights


def _load_callable(spec: str):
    if ":" not in spec:
        raise ValueError(f"Expected 'module.path:callable', got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    obj = importlib.import_module(mod_name)
    for part in attr_name.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec!r} is not callable")
    return obj


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strategy-builder",
        description="L2a Strategy Construction Layer CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate card.yaml and optional factor manifest.")
    p_val.add_argument("--card", required=True)
    p_val.add_argument("--factor-manifest", default=None)

    p_build = sub.add_parser("build", help="Run a strategy entrypoint locally and export weights Parquet.")
    p_build.add_argument("--entrypoint", required=True)
    p_build.add_argument("--card", required=True)
    p_build.add_argument("--qdata-root", required=True)
    p_build.add_argument("--table", default="stock_daily")
    p_build.add_argument("--start-date", default=None)
    p_build.add_argument("--end-date", default=None)
    p_build.add_argument("--preset", default=None)
    p_build.add_argument("--output-dir", default="out/weights")

    p_sub = sub.add_parser("submit", help="Submit strategy entrypoint to strategy-evaluation check.")
    p_sub.add_argument("--entrypoint", required=True)
    p_sub.add_argument("--card", required=True)
    p_sub.add_argument("--qdata-root", required=True)
    p_sub.add_argument("--start-date", default=None)
    p_sub.add_argument("--end-date", default=None)
    p_sub.add_argument("--factor-manifest", default=None)
    p_sub.add_argument("--bundle-dir", default=None)
    p_sub.add_argument("--ortho-scope", default="incremental", choices=("incremental", "standalone_new_track"))
    p_sub.add_argument("--output-dir", default="artifacts/strategy_eval")
    p_sub.add_argument("--ledger-path", default="var/strategy_eval/trial_ledger.jsonl")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "validate":
        card = load_strategy_card(args.card)
        errs = card.validate()
        if args.factor_manifest:
            mf = load_factor_manifest(args.factor_manifest)
            res = validate_card_against_manifest(card, mf)
            if not res.passed:
                errs.extend(res.reasons)
        print(json.dumps({"strategy_id": card.strategy_id, "valid": len(errs) == 0, "errors": errs}, ensure_ascii=False))
        return 0 if not errs else 2

    if args.command == "build":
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
        proc = run_strategy_eval_check(
            entrypoint=args.entrypoint,
            card_path=args.card,
            qdata_root=args.qdata_root,
            start_date=args.start_date,
            end_date=args.end_date,
            factor_manifest=args.factor_manifest,
            bundle_dir=args.bundle_dir,
            ortho_scope=args.ortho_scope,
            output_dir=args.output_dir,
            ledger_path=args.ledger_path,
        )
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        return proc.returncode

    return 1


if __name__ == "__main__":
    sys.exit(main())

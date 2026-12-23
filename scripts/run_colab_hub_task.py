#!/usr/bin/env python3
"""Colab Hub hook (`qsearch/Quant_Runner_Hub.ipynb`) for batch strategy build + strategy-eval submission."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from strategy_builder.eval_bridge import run_strategy_eval_check


def run_batch(
    *,
    objectives: list[str],
    qdata_root: str,
    factor_manifest: str | None = None,
    bundle_dir: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    benchmark: str | None = None,
    ortho_scope: str = "incremental",
    output_root: str = "artifacts/strategy_eval",
    ledger_path: str = "var/strategy_eval/trial_ledger.jsonl",
) -> dict[str, dict[str, object]]:
    results: dict[str, dict[str, object]] = {}
    repo_root = Path(__file__).resolve().parents[1]
    for obj in objectives:
        if not obj.isidentifier():
            results[obj] = {
                "returncode": 2,
                "stdout": "",
                "stderr": f"Invalid objective identifier: {obj!r}",
            }
            continue
        card_path = repo_root / "research" / obj / "card.yaml"
        if not card_path.is_file():
            results[obj] = {
                "returncode": 2,
                "stdout": "",
                "stderr": f"card.yaml not found at {card_path}",
            }
            continue
        entrypoint = f"research.{obj}.strategy:build_weights"
        out_dir = Path(output_root) / obj
        try:
            proc = run_strategy_eval_check(
                entrypoint=entrypoint,
                card_path=card_path,
                qdata_root=qdata_root,
                start_date=start_date,
                end_date=end_date,
                benchmark=benchmark,
                factor_manifest=factor_manifest,
                bundle_dir=bundle_dir,
                ortho_scope=ortho_scope,
                output_dir=out_dir,
                ledger_path=ledger_path,
            )
            results[obj] = {
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        except (ValueError, subprocess.TimeoutExpired, OSError) as exc:
            results[obj] = {
                "returncode": 2,
                "stdout": "",
                "stderr": str(exc),
            }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch submit objectives to strategy-evaluation from Colab Hub.")
    parser.add_argument("--objectives", nargs="+", required=True)
    parser.add_argument("--qdata-root", required=True)
    parser.add_argument("--factor-manifest", default=None)
    parser.add_argument("--bundle-dir", default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--ortho-scope", default="incremental", choices=("incremental", "standalone_new_track"))
    parser.add_argument("--output-root", default="artifacts/strategy_eval")
    parser.add_argument("--ledger-path", default="var/strategy_eval/trial_ledger.jsonl")
    args = parser.parse_args(argv)

    res = run_batch(
        objectives=args.objectives,
        qdata_root=args.qdata_root,
        factor_manifest=args.factor_manifest,
        bundle_dir=args.bundle_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        benchmark=args.benchmark,
        ortho_scope=args.ortho_scope,
        output_root=args.output_root,
        ledger_path=args.ledger_path,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if all(v["returncode"] == 0 for v in res.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())

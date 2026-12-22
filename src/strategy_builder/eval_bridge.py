"""Thin subprocess bridge to invoke `strategy-eval check` without importing evaluation internals."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def build_strategy_eval_command(
    *,
    entrypoint: str | None = None,
    signals_path: str | Path | None = None,
    card_path: str | Path,
    qdata_root: str | Path | None = None,
    market_data_path: str | Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    factor_manifest: str | Path | None = None,
    bundle_dir: str | Path | None = None,
    ortho_scope: str = "incremental",
    output_dir: str | Path = "artifacts/strategy_eval",
    ledger_path: str | Path = "var/strategy_eval/trial_ledger.jsonl",
) -> list[str]:
    """Construct exact CLI arguments for `strategy-evaluation` v0.3.2 `check`."""
    if bool(entrypoint) == bool(signals_path):
        raise ValueError("Specify exactly one of entrypoint or signals_path")
    if bool(qdata_root) == bool(market_data_path):
        raise ValueError("Specify exactly one of qdata_root or market_data_path")

    cmd = [sys.executable, "-m", "strategy_evaluation.cli", "check"]
    if entrypoint:
        cmd.extend(["--entrypoint", entrypoint])
    else:
        cmd.extend(["--signals", str(signals_path)])

    cmd.extend(["--card", str(card_path)])
    if qdata_root:
        cmd.extend(["--qdata-root", str(qdata_root)])
    else:
        cmd.extend(["--market-data", str(market_data_path)])

    if start_date:
        cmd.extend(["--start-date", start_date])
    if end_date:
        cmd.extend(["--end-date", end_date])
    if factor_manifest:
        cmd.extend(["--factor-manifest", str(factor_manifest)])
    if bundle_dir:
        cmd.extend(["--bundle-dir", str(bundle_dir)])

    cmd.extend(
        [
            "--ortho-scope",
            ortho_scope,
            "--output-dir",
            str(output_dir),
            "--ledger-path",
            str(ledger_path),
        ]
    )
    return cmd


def run_strategy_eval_check(**kwargs) -> subprocess.CompletedProcess[str]:
    """Run `strategy-eval check` in an isolated subprocess to preserve strict layer boundaries."""
    cmd = build_strategy_eval_command(**kwargs)
    return subprocess.run(cmd, capture_output=True, text=True, check=False)

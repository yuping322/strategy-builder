"""Thin subprocess bridge to invoke `strategy-eval check` without importing evaluation internals."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strategy_builder.qdata_bridge import resolve_qdata_root


@dataclass(frozen=True)
class EvalRunResult:
    """Structured result from an isolated `strategy-eval check` subprocess run."""

    returncode: int
    command: tuple[str, ...]
    stdout: str
    stderr: str
    passport_path: Path | None = None
    verdict: str | None = None
    approved_presets: tuple[str, ...] = ()


ALLOWED_ORTHO_SCOPES: tuple[str, ...] = ("incremental", "standalone_new_track")


def build_strategy_eval_command(
    *,
    entrypoint: str | None = None,
    signals_path: str | Path | None = None,
    card_path: str | Path,
    qdata_root: str | Path | None = None,
    market_data_path: str | Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    benchmark: str | None = None,
    factor_manifest: str | Path | None = None,
    bundle_dir: str | Path | None = None,
    ortho_scope: str = "incremental",
    output_dir: str | Path = "artifacts/strategy_eval",
    ledger_path: str | Path = "var/strategy_eval/trial_ledger.jsonl",
) -> list[str]:
    """Construct exact CLI arguments for `strategy-evaluation` v0.3.3 `check`."""
    if entrypoint is not None and not isinstance(entrypoint, str):
        raise ValueError(f"entrypoint must be a string, got {type(entrypoint).__name__}")
    if signals_path is not None and not isinstance(signals_path, (str, Path)):
        raise ValueError(f"signals_path must be a str or Path, got {type(signals_path).__name__}")
    norm_entry = entrypoint.strip() if isinstance(entrypoint, str) else ""
    norm_signals = str(signals_path).strip() if signals_path is not None else ""
    if bool(norm_entry) == bool(norm_signals):
        raise ValueError("Specify exactly one of entrypoint or signals_path")
    entrypoint = norm_entry or None
    signals_path = norm_signals or None
    for _req_name, _req_val in (
        ("card_path", card_path),
        ("output_dir", output_dir),
        ("ledger_path", ledger_path),
    ):
        if not isinstance(_req_val, (str, Path)) or not str(_req_val).strip():
            raise ValueError(f"{_req_name} must be a non-empty path, got {_req_val!r}")
    for _opt_name, _opt_val in (
        ("factor_manifest", factor_manifest),
        ("bundle_dir", bundle_dir),
    ):
        if _opt_val is not None and (not isinstance(_opt_val, (str, Path)) or not str(_opt_val).strip()):
            raise ValueError(f"{_opt_name} must be a non-empty path, got {_opt_val!r}")
    norm_qdata = str(qdata_root).strip() if qdata_root is not None else ""
    norm_market = str(market_data_path).strip() if market_data_path is not None else ""
    if norm_qdata and norm_market:
        raise ValueError("Specify only one of qdata_root or market_data_path")
    if not norm_qdata and not norm_market:
        resolved = resolve_qdata_root()
        norm_qdata = str(resolved) if resolved is not None else ""
    if not norm_qdata and not norm_market:
        raise ValueError(
            "Specify qdata_root or market_data_path (or set QDATA_ROOT / QDATA_MARKET_DATA_DIR)"
        )
    qdata_root = norm_qdata or None
    market_data_path = norm_market or None
    if ortho_scope not in ALLOWED_ORTHO_SCOPES:
        raise ValueError(
            f"Unsupported ortho_scope={ortho_scope!r}; expected one of {ALLOWED_ORTHO_SCOPES}"
        )
    for _arg_name, _arg_val in (
        ("entrypoint", entrypoint),
        ("start_date", start_date),
        ("end_date", end_date),
        ("benchmark", benchmark),
    ):
        if _arg_val is not None and (not isinstance(_arg_val, str) or not _arg_val.strip()):
            raise ValueError(f"{_arg_name} must be a non-empty string, got {_arg_val!r}")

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
    if benchmark:
        cmd.extend(["--benchmark", benchmark])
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


def _file_sig(p: Path) -> tuple[int, int, int]:
    st = p.stat()
    return (st.st_mtime_ns, st.st_ino, st.st_size)


def _snapshot_passports(output_dir: Path) -> dict[Path, tuple[int, int, int]]:
    if not output_dir.is_dir():
        return {}
    return {p.resolve(): _file_sig(p) for p in output_dir.glob("*passport*.json") if p.is_file()}


def _discover_passport(
    output_dir: Path,
    *,
    before_snapshot: dict[Path, tuple[int, int, int]] | None = None,
) -> tuple[Path | None, str | None, tuple[str, ...]]:
    if not output_dir.is_dir():
        return None, None, ()
    all_candidates = sorted(
        (p for p in output_dir.glob("*passport*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    if before_snapshot is not None:
        fresh = [
            p
            for p in all_candidates
            if p.resolve() not in before_snapshot
            or _file_sig(p) != before_snapshot[p.resolve()]
        ]
        candidates = fresh
    else:
        candidates = all_candidates
    if not candidates:
        return None, None, ()
    pp_path = candidates[0]
    try:
        data = json.loads(pp_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            return pp_path, None, ()
        raw_verdict = data.get("verdict")
        verdict = raw_verdict if isinstance(raw_verdict, str) else None
        raw_approved = data.get("approved_presets")
        approved = (
            tuple(x for x in raw_approved if isinstance(x, str))
            if isinstance(raw_approved, list)
            else ()
        )
        return pp_path, verdict, approved
    except (OSError, ValueError):
        return pp_path, None, ()


def run_strategy_eval_check(
    *,
    timeout_seconds: float | None = 1800.0,
    **kwargs: Any,
) -> EvalRunResult:
    """Run `strategy-eval check` in an isolated subprocess with timeout and structured parsing."""
    if timeout_seconds is not None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) <= 0.0
        ):
            raise ValueError(
                f"timeout_seconds must be a positive finite number or None, got {timeout_seconds!r}"
            )
    cmd = build_strategy_eval_command(**kwargs)
    out_dir = Path(kwargs.get("output_dir", "artifacts/strategy_eval"))
    before = _snapshot_passports(out_dir)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_seconds,
    )
    pp_path, verdict, approved = _discover_passport(out_dir, before_snapshot=before)
    return EvalRunResult(
        returncode=proc.returncode,
        command=tuple(cmd),
        stdout=proc.stdout,
        stderr=proc.stderr,
        passport_path=pp_path,
        verdict=verdict,
        approved_presets=approved,
    )

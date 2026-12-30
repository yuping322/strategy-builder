"""Workspace CLI, separate from the trusted 2.x single-file commands."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from pathlib import Path
from typing import Any

from .generation import generate, messages
from .inputs import require
from .research import handover, parity, report, review, verified_result
from .workspace import JSON, freeze, initialize, read, run_dev, snapshot, verify

COMMANDS = "init context catalog generate inspect validate test build run diagnose compare freeze submit report feedback parity export-saa".split()


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="strategy-builder")
    sub = root.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        cmd = sub.add_parser(name)
        cmd.add_argument("--workspace", type=Path, required=True)
        if name == "init":
            cmd.add_argument("--task", required=True, type=Path)
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument("--market-data", type=Path)
            group.add_argument("--qdata-root", type=Path)
            for flag in ("parent", "factor-data", "factor-manifest"):
                cmd.add_argument("--" + flag, type=Path)
            for flag in ("start-date", "end-date", "snapshot"):
                cmd.add_argument("--" + flag)
            cmd.add_argument("--factor", action="append", default=[])
        elif name == "catalog":
            cmd.add_argument("section", choices=("data", "factors", "primitives", "constraints"))
        elif name in ("context", "generate"):
            cmd.add_argument("--repair", action="store_true")
            if name == "generate":
                cmd.add_argument("--model", required=True)
                cmd.add_argument("--response", type=Path)
                cmd.add_argument("--llm", action="store_true")
                cmd.add_argument("--repairs", type=int, default=0)
                cmd.add_argument("--test", action="store_true")
        elif name == "run":
            cmd.add_argument("--stage", choices=["development"], default="development")
        elif name in ("diagnose", "compare", "submit"):
            cmd.add_argument("--bundle-dir", type=Path)
            if name == "submit":
                cmd.add_argument("--freeze-id", required=True)
                cmd.add_argument("--validation-data", type=Path)
                cmd.add_argument("--ledger-path", type=Path)
        elif name == "export-saa":
            cmd.add_argument("--freeze-id", required=True)
            cmd.add_argument("--preset", required=True)
            cmd.add_argument("--output-dir", type=Path, required=True)
        elif name == "parity":
            cmd.add_argument("--weights", type=Path, required=True)
            cmd.add_argument("--preset", required=True)
    return root


def dispatch(w: Path, task: JSON, args: Any) -> Any:
    name = args.command
    if name == "context":
        return messages(w, args.repair)
    if name == "catalog":
        return read(w / "context/catalog.json")[args.section]
    if name == "generate":
        return generate(w, task, args)
    if name in ("inspect", "validate"):
        return snapshot(w, task)[0]
    if name in ("test", "build", "run"):
        return run_dev(w, task)
    if name == "freeze":
        return freeze(w, task)
    if name in ("diagnose", "compare", "submit"):
        return review(w, task, args)
    if name == "report":
        if (w / "evaluation").exists():
            result = verified_result(w, read(w / "evaluation/reservation.json")["freeze_id"])
        else:
            result = read(w / "result.json")
            require(
                result.get("scope") == "development"
                and result == read(w / "feedback.json")
                and result["candidate_id"] == snapshot(w, task)[0]["candidate_id"],
                "stale diagnostics",
            )
        report(w, result)
        return result
    if name == "export-saa":
        return handover(w, args.freeze_id, args.preset, args.output_dir)
    if name == "parity":
        return parity(w, args.weights, args.preset)
    return read(w / "feedback.json")


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    w = args.workspace.resolve()
    try:
        if args.command == "init":
            repo = Path(__file__).resolve().parents[2]
            require(
                not ((repo / ".git").is_dir() and w.is_relative_to(repo)),
                "choose external workspace",
            )
            result = initialize(w, args)
        else:
            with (w / "control.json").open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = dispatch(w, verify(w), args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except Exception as exc:
        # Third-party providers have their own exception types. Preserve the
        # command's machine-readable error protocol at this outer boundary.
        print(
            json.dumps(
                {"stage": args.command, "type": type(exc).__name__, "error": str(exc)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

#!/usr/bin/env python3
"""Local preview runner for quality_shareholder_return_v2."""

from __future__ import annotations

import argparse
from pathlib import Path

from strategy_builder.cli import main as builder_main

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdata-root", required=True)
    parser.add_argument("--preset", default=None)
    parser.add_argument("--output-dir", default="out/weights")
    args = parser.parse_args()
    argv = [
        "build",
        "--entrypoint",
        "research.objective_04_quality_shareholder_return.strategy:build_weights",
        "--card",
        str(HERE / "card.yaml"),
        "--qdata-root",
        args.qdata_root,
        "--output-dir",
        args.output_dir,
    ]
    if args.preset:
        argv.extend(["--preset", args.preset])
    return builder_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

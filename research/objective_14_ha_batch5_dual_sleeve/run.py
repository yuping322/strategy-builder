#!/usr/bin/env python3
"""Local preview runner for ha_batch5_dual_sleeve_v1."""

from __future__ import annotations

import argparse
from pathlib import Path

from strategy_builder.cli import main as builder_main

HERE = Path(__file__).resolve().parent

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--qdata-root', required=True)
    parser.add_argument('--preset', default=None)
    parser.add_argument('--output-dir', default='out/weights')
    args = parser.parse_args()
    return builder_main([
        'build',
        '--entrypoint', 'research.objective_14_ha_batch5_dual_sleeve.strategy:build_weights',
        '--card', str(HERE / 'card.yaml'),
        '--qdata-root', args.qdata_root,
        '--output-dir', args.output_dir,
        *(['--preset', args.preset] if args.preset else []),
    ])

if __name__ == '__main__':
    raise SystemExit(main())

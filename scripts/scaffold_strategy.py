#!/usr/bin/env python3
"""Lightweight scaffolder creating a v2.0 5-file strategy directory under research/."""

from __future__ import annotations

import argparse
from pathlib import Path

from strategy_builder.contract import is_safe_identifier

ROOT = Path(__file__).resolve().parents[1]


def scaffold_strategy(
    objective_dir_name: str,
    *,
    strategy_id: str,
    track: str = "low_freq",
    signal_origin: str = "non_factor",
    base_dir: Path | None = None,
) -> Path:
    if not objective_dir_name.isidentifier():
        raise ValueError(
            f"objective_dir_name must be a valid Python identifier, got {objective_dir_name!r}"
        )
    if not is_safe_identifier(strategy_id):
        raise ValueError(f"strategy_id {strategy_id!r} contains unsafe path characters")
    root = base_dir or ROOT
    target = root / "research" / objective_dir_name
    tests_dir = target / "tests"
    if target.exists():
        raise FileExistsError(f"Target strategy directory already exists: {target}")

    tests_dir.mkdir(parents=True, exist_ok=False)
    (target / "__init__.py").write_text("", encoding="utf-8")

    (target / "README.md").write_text(
        f"# {strategy_id}\n\n"
        f"- **Objective Directory**: `research/{objective_dir_name}`\n"
        f"- **Track**: `{track}`\n"
        f"- **Signal Origin**: `{signal_origin}`\n"
        f"- **Return Hypothesis**: Describe the economic mechanism and known failure regimes.\n"
        f"- **Evaluation Gate**: Submit via `strategy-eval check --entrypoint research.{objective_dir_name}.strategy:build_weights --card research/{objective_dir_name}/card.yaml`.\n",
        encoding="utf-8",
    )

    factor_block = (
        "factor_deps:\n  - factor_id: replace_with_admitted_factor_id\n    usage: primary\n"
        if signal_origin == "factor"
        else "factor_deps: []\n"
    )
    (target / "card.yaml").write_text(
        f"strategy_id: {strategy_id}\n"
        f"family_id: {strategy_id}\n"
        f'version: "1.0.0"\n'
        f"track: {track}\n"
        f"rebalance_type: periodic\n"
        f"execution_timing: t_close_to_t1_vwap\n"
        f"required_data_feeds:\n"
        f"  - fulla_daily\n"
        f"max_portfolio_weight: 0.25\n"
        f"max_single_stock_weight: 0.06\n"
        f"max_industry_weight: 0.20\n"
        f"signal_origin: {signal_origin}\n"
        f"signal_semantics: target_portfolio\n"
        f"{factor_block}"
        f"presets:\n"
        f"  compact_20:\n"
        f"    tranche_divisor: 1\n"
        f'    description: "20-stock rank-buffered sleeve (<=5% single stock)"\n'
        f"    params:\n"
        f"      top_k: 20\n"
        f"      lookback: 40\n"
        f"      rebal_every: 30\n"
        f"      min_adv20: 30000000.0\n"
        f"      rank_buffer: 250\n"
        f"      max_replace: 4\n",
        encoding="utf-8",
    )

    template_src = (ROOT / "templates" / "strategy_template.py").read_text(encoding="utf-8")
    (target / "strategy.py").write_text(template_src, encoding="utf-8")

    (target / "run.py").write_text(
        f'#!/usr/bin/env python3\n"""Local preview runner for {strategy_id}."""\n\n'
        "from __future__ import annotations\n\n"
        "import argparse\n"
        "from pathlib import Path\n\n"
        "from strategy_builder.cli import main as builder_main\n\n"
        "HERE = Path(__file__).resolve().parent\n\n"
        "def main() -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--qdata-root', required=True)\n"
        "    parser.add_argument('--preset', default=None)\n"
        "    parser.add_argument('--output-dir', default='out/weights')\n"
        "    args = parser.parse_args()\n"
        "    return builder_main([\n"
        "        'build',\n"
        f"        '--entrypoint', 'research.{objective_dir_name}.strategy:build_weights',\n"
        "        '--card', str(HERE / 'card.yaml'),\n"
        "        '--qdata-root', args.qdata_root,\n"
        "        '--output-dir', args.output_dir,\n"
        "        *(['--preset', args.preset] if args.preset else []),\n"
        "    ])\n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )

    (tests_dir / "test_strategy.py").write_text(
        f'"""Contract, determinism, and 2-cutoff causality tests for {strategy_id}."""\n\n'
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n"
        f"from research.{objective_dir_name}.strategy import build_weights\n"
        "from research.testing.fixtures import make_synthetic_market_panel\n"
        "from strategy_builder.contract import (\n"
        "    StrategyContext,\n"
        "    compute_weights_sha256,\n"
        "    load_strategy_card,\n"
        "    validate_target_weights_frame,\n"
        ")\n\n"
        "CARD_PATH = Path(__file__).resolve().parents[1] / 'card.yaml'\n\n"
        "def test_contract_determinism_and_causality() -> None:\n"
        "    card = load_strategy_card(CARD_PATH)\n"
        "    assert card.validate() == []\n"
        "    panel = make_synthetic_market_panel(n_days=90, n_symbols=16)\n"
        "    preset = card.get_preset()\n"
        "    ctx1 = StrategyContext(market_data=panel.copy(), as_of=panel['date'].max(), preset_params=dict(preset.params), card=card, seed=0)\n"
        "    ctx2 = StrategyContext(market_data=panel.copy(), as_of=panel['date'].max(), preset_params=dict(preset.params), card=card, seed=0)\n"
        "    w1, errs = validate_target_weights_frame(build_weights(ctx1))\n"
        "    w2, _ = validate_target_weights_frame(build_weights(ctx2))\n"
        "    assert errs == []\n"
        "    assert compute_weights_sha256(w1) == compute_weights_sha256(w2)\n"
        "    cutoff = sorted(panel['date'].unique())[60]\n"
        "    trunc = panel[panel['date'] <= cutoff].copy()\n"
        "    wt, _ = validate_target_weights_frame(build_weights(StrategyContext(market_data=trunc, as_of=cutoff, preset_params=dict(preset.params), card=card, seed=0)))\n"
        "    assert compute_weights_sha256(wt) == compute_weights_sha256(w1[w1['date'] <= cutoff])\n",
        encoding="utf-8",
    )
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Scaffold a new v2.0 5-file strategy directory.")
    parser.add_argument("objective_dir_name", help="e.g. objective_13_earnings_pead")
    parser.add_argument("--strategy-id", required=True)
    parser.add_argument("--track", default="low_freq", choices=("low_freq", "mid_freq", "event_pulse"))
    parser.add_argument("--signal-origin", default="non_factor", choices=("factor", "non_factor"))
    args = parser.parse_args()
    out = scaffold_strategy(
        args.objective_dir_name,
        strategy_id=args.strategy_id,
        track=args.track,
        signal_origin=args.signal_origin,
    )
    print(f"Scaffolded v2.0 strategy at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

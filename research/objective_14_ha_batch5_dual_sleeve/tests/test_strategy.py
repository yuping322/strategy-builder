"""Contract, determinism, and 2-cutoff causality tests for ha_batch5_dual_sleeve_v1."""

from __future__ import annotations

from pathlib import Path

from research.objective_14_ha_batch5_dual_sleeve.strategy import build_weights
from research.testing.fixtures import make_synthetic_market_panel
from strategy_builder.contract import (
    StrategyContext,
    compute_weights_sha256,
    load_strategy_card,
    validate_target_weights_frame,
)

CARD_PATH = Path(__file__).resolve().parents[1] / 'card.yaml'

def test_contract_determinism_and_causality() -> None:
    card = load_strategy_card(CARD_PATH)
    assert card.validate() == []
    panel = make_synthetic_market_panel(n_days=90, n_symbols=16)
    preset = card.get_preset()
    ctx1 = StrategyContext(market_data=panel.copy(), as_of=panel['date'].max(), preset_params=dict(preset.params), card=card, seed=0)
    ctx2 = StrategyContext(market_data=panel.copy(), as_of=panel['date'].max(), preset_params=dict(preset.params), card=card, seed=0)
    w1, errs = validate_target_weights_frame(build_weights(ctx1))
    w2, _ = validate_target_weights_frame(build_weights(ctx2))
    assert errs == []
    assert compute_weights_sha256(w1) == compute_weights_sha256(w2)
    cutoff = sorted(panel['date'].unique())[60]
    trunc = panel[panel['date'] <= cutoff].copy()
    wt, _ = validate_target_weights_frame(build_weights(StrategyContext(market_data=trunc, as_of=cutoff, preset_params=dict(preset.params), card=card, seed=0)))
    assert compute_weights_sha256(wt) == compute_weights_sha256(w1[w1['date'] <= cutoff])

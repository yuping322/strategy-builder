"""Unit tests for objective_11_ah_relative_value."""

from __future__ import annotations

from pathlib import Path

from research.objective_11_ah_relative_value.strategy import build_weights
from research.testing.fixtures import make_synthetic_market_panel
from strategy_builder.contract import (
    StrategyContext,
    compute_weights_sha256,
    load_strategy_card,
    validate_target_weights_frame,
)

CARD_PATH = Path(__file__).resolve().parents[1] / "card.yaml"


def test_objective_11_presets_valid_and_causal() -> None:
    card = load_strategy_card(CARD_PATH)
    assert card.validate() == []
    panel = make_synthetic_market_panel(n_days=95, n_symbols=16, seed=31)
    cutoff = sorted(panel["date"].unique())[68]
    trunc = panel[panel["date"] <= cutoff].copy()

    for preset in card.presets:
        w_full, errs = validate_target_weights_frame(
            build_weights(
                StrategyContext(
                    market_data=panel,
                    as_of=panel["date"].max(),
                    preset_params=dict(preset.params),
                    card=card,
                    seed=0,
                )
            )
        )
        assert errs == []
        w_trunc, errs_t = validate_target_weights_frame(
            build_weights(
                StrategyContext(
                    market_data=trunc,
                    as_of=cutoff,
                    preset_params=dict(preset.params),
                    card=card,
                    seed=0,
                )
            )
        )
        assert errs_t == []
        assert compute_weights_sha256(w_trunc) == compute_weights_sha256(
            w_full[w_full["date"] <= cutoff]
        )

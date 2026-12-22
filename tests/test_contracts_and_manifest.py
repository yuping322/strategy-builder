"""Unit tests for StrategyCard validation, preset caps, and factor_manifest/1.0 gating."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.testing.fixtures import write_synthetic_factor_manifest
from strategy_builder.contract import (
    compute_weights_sha256,
    load_strategy_card,
    validate_target_weights_frame,
)
from strategy_builder.manifest_loader import (
    load_factor_manifest,
    validate_card_against_manifest,
)


def _base_card_dict() -> dict:
    return {
        "strategy_id": "unit_test_strat_v1",
        "family_id": "unit_test_strat",
        "version": "1.0.0",
        "track": "low_freq",
        "rebalance_type": "periodic",
        "execution_timing": "t_close_to_t1_vwap",
        "required_data_feeds": ["fulla_daily"],
        "max_portfolio_weight": 0.25,
        "signal_origin": "factor",
        "factor_deps": [
            {"factor_id": "fc_quality_stability_60d", "usage": "primary"},
            {"factor_id": "fc_crowding_vol_gate_20d", "usage": "gate"},
        ],
        "presets": {
            "p1": {"tranche_divisor": 1, "params": {"top_k": 10}},
            "p2": {"tranche_divisor": 2, "params": {"top_k": 20}},
        },
    }


def test_valid_card_and_manifest_pass(tmp_path: Path) -> None:
    card = load_strategy_card(_base_card_dict())
    assert card.validate() == []
    mf = load_factor_manifest(write_synthetic_factor_manifest(tmp_path / "manifest.json"))
    res = validate_card_against_manifest(card, mf)
    assert res.passed is True
    assert mf.get_direction("fc_quality_stability_60d") == 1
    assert mf.get_direction("fc_crowding_vol_gate_20d") == -1


def test_preset_cap_exceeded_rejected() -> None:
    raw = _base_card_dict()
    raw["presets"] = {
        f"p{i}": {"tranche_divisor": 1, "params": {"top_k": 10 + i}} for i in range(4)
    }
    errs = load_strategy_card(raw).validate()
    assert any("too many presets" in e for e in errs)


def test_periodic_missing_tranche_divisor_rejected() -> None:
    raw = _base_card_dict()
    raw["presets"] = {"p1": {"params": {"top_k": 10}}}
    errs = load_strategy_card(raw).validate()
    assert any("tranche_divisor" in e for e in errs)


def test_gate_only_as_primary_rejected(tmp_path: Path) -> None:
    raw = _base_card_dict()
    raw["factor_deps"] = [{"factor_id": "fc_crowding_vol_gate_20d", "usage": "primary"}]
    card = load_strategy_card(raw)
    mf = load_factor_manifest(write_synthetic_factor_manifest(tmp_path / "manifest.json"))
    res = validate_card_against_manifest(card, mf)
    assert res.passed is False
    assert any("GATE_ONLY" in r for r in res.reasons)


def test_non_factor_exempt_from_manifest() -> None:
    raw = _base_card_dict()
    raw["signal_origin"] = "non_factor"
    raw["factor_deps"] = []
    card = load_strategy_card(raw)
    assert card.validate() == []
    assert validate_card_against_manifest(card, None).passed is True


def test_weights_validation_and_sha256_stability() -> None:
    df = pd.DataFrame(
        [
            {"date": "2024-01-03", "symbol": "000001.SZ", "weight": 0.5},
            {"date": "2024-01-03", "symbol": "600000.SH", "weight": 0.5},
        ]
    )
    norm, errs = validate_target_weights_frame(df)
    assert errs == []
    h1 = compute_weights_sha256(norm)
    h2 = compute_weights_sha256(df.iloc[::-1])
    assert h1 == h2

    bad = pd.DataFrame([{"date": "2024-01-03", "symbol": "000001.SZ", "weight": 1.2}])
    _, bad_errs = validate_target_weights_frame(bad)
    assert any("exceeds 1.0" in e for e in bad_errs)

"""Real end-to-end integration test against strategy-evaluation v0.3.2 (Gate 1-4 + passport verify)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from research.testing.fixtures import (
    write_synthetic_factor_manifest,
    write_synthetic_qdata_lake,
    write_synthetic_reference_bundle,
)
from strategy_builder.eval_bridge import run_strategy_eval_check

HAS_SE = importlib.util.find_spec("strategy_evaluation") is not None


@pytest.mark.skipif(not HAS_SE, reason="strategy-evaluation not installed in current environment")
def test_e2e_submit_factor_strategy_to_strategy_evaluation_v032(tmp_path: Path) -> None:
    from strategy_evaluation.passport.schema import verify_strategy_passport

    lake = write_synthetic_qdata_lake(
        tmp_path / "qdata",
        n_days=260,
        n_symbols=60,
        seed=42,
        alpha_spread=0.0006,
        vol_spread=0.006,
        base_price=6.0,
    )
    manifest = write_synthetic_factor_manifest(tmp_path / "admitted_factors_manifest.json")
    dates = pd.bdate_range("2023-01-03", periods=260)
    bundle = write_synthetic_reference_bundle(tmp_path / "live_reference_bundle", dates=dates)
    out_dir = tmp_path / "se_out"
    ledger = tmp_path / "trial_ledger.jsonl"

    proc = run_strategy_eval_check(
        entrypoint="research.objective_04_quality_shareholder_return.strategy:build_weights",
        card_path="research/objective_04_quality_shareholder_return/card.yaml",
        qdata_root=lake,
        factor_manifest=manifest,
        bundle_dir=bundle,
        ortho_scope="incremental",
        output_dir=out_dir,
        ledger_path=ledger,
    )
    assert proc.stdout.strip(), f"Empty stdout; stderr={proc.stderr}"
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["strategy_id"] == "quality_shareholder_return_v2"

    passport_path = out_dir / "quality_shareholder_return_v2_passport.json"
    assert passport_path.is_file(), f"Missing passport; stderr={proc.stderr}"
    passport = json.loads(passport_path.read_text(encoding="utf-8"))
    assert passport["schema_version"] == "strategy_passport/1.0"
    assert passport["mode"] == "entrypoint"
    assert passport["manifest_commit"] == "8f0fbed_test"
    assert passport["verdict"] == "PASS", f"Unexpected REJECT: {passport.get('rejected_presets')}"
    assert len(passport["approved_presets"]) >= 1
    ver = verify_strategy_passport(passport_path)
    assert ver.valid is True, f"Passport verification failed: {ver.errors}"
    assert ledger.is_file()


@pytest.mark.skipif(not HAS_SE, reason="strategy-evaluation not installed in current environment")
def test_e2e_submit_non_factor_etf_strategy_to_strategy_evaluation_v032(tmp_path: Path) -> None:
    from strategy_evaluation.passport.schema import verify_strategy_passport

    lake = write_synthetic_qdata_lake(tmp_path / "qdata", n_days=260, n_symbols=16, seed=99)
    dates = pd.bdate_range("2023-01-03", periods=260)
    bundle = write_synthetic_reference_bundle(tmp_path / "live_reference_bundle", dates=dates)
    out_dir = tmp_path / "se_out_etf"
    ledger = tmp_path / "trial_ledger_etf.jsonl"

    proc = run_strategy_eval_check(
        entrypoint="research.objective_06_etf_trend_defense.strategy:build_weights",
        card_path="research/objective_06_etf_trend_defense/card.yaml",
        qdata_root=lake,
        bundle_dir=bundle,
        ortho_scope="standalone_new_track",
        output_dir=out_dir,
        ledger_path=ledger,
    )
    assert proc.stdout.strip(), f"Empty stdout; stderr={proc.stderr}"
    passport_path = out_dir / "etf_trend_defense_v2_passport.json"
    assert passport_path.is_file()
    passport = json.loads(passport_path.read_text(encoding="utf-8"))
    assert passport["schema_version"] == "strategy_passport/1.0"
    assert passport["mode"] == "entrypoint"
    assert passport["orthogonality_scope"] == "standalone_new_track"
    assert passport["verdict"] in ("PASS", "REJECT")
    # Gate 1 (contract, feeds, 5-cutoff causality, 0-seed determinism) must have zero failures
    all_reasons = [r for reasons in passport.get("rejected_presets", {}).values() for r in reasons]
    assert not any("CAUSAL" in r or "DETERMINIS" in r or "FEED" in r for r in all_reasons)
    if passport["verdict"] == "PASS":
        assert verify_strategy_passport(passport_path).valid is True
    assert ledger.is_file()

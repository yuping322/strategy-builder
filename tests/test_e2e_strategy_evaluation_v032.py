"""Real end-to-end integration test against strategy-evaluation (Gate 1-4 + passport verify)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from strategy_builder.eval_bridge import run_strategy_eval_check
from tests.fixtures import (
    write_synthetic_factor_manifest,
    write_synthetic_qdata_lake,
    write_synthetic_reference_bundle,
    write_synthetic_strategy_fixture,
)

HAS_SE = importlib.util.find_spec("strategy_evaluation") is not None


@pytest.mark.skipif(not HAS_SE, reason="strategy-evaluation not installed in current environment")
def test_e2e_submit_external_strategy_to_strategy_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    ext_pkg = tmp_path / "e2e_ext_pkg"
    _, card_yaml = write_synthetic_strategy_fixture(
        ext_pkg, strategy_id="e2e_external_demo_v1", signal_origin="factor"
    )
    (ext_pkg / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    proc = run_strategy_eval_check(
        entrypoint="e2e_ext_pkg.strategy:build_weights",
        card_path=card_yaml,
        qdata_root=lake,
        factor_manifest=manifest,
        bundle_dir=bundle,
        ortho_scope="incremental",
        output_dir=out_dir,
        ledger_path=ledger,
    )
    assert proc.stdout.strip(), f"Empty stdout; stderr={proc.stderr}"
    passport_path = out_dir / "e2e_external_demo_v1_passport.json"
    assert passport_path.is_file(), f"Missing passport; stderr={proc.stderr}"
    passport = json.loads(passport_path.read_text(encoding="utf-8"))
    assert passport["schema_version"] == "strategy_passport/1.0"
    assert passport["mode"] == "entrypoint"
    if passport["verdict"] == "PASS":
        assert verify_strategy_passport(passport_path).valid is True
    assert ledger.is_file()

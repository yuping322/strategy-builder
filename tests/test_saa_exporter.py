"""Tests for SAA-compliant zero-dependency strategy package exporter (incl. hash-drift & expiry gates)."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from strategy_builder.cli import main as cli_main
from strategy_builder.contract import load_strategy_card
from strategy_builder.saa_exporter import (
    compute_logic_sha256_from_source,
    compute_passport_sha256,
    export_saa_package,
    verify_zero_external_dependencies,
)
from tests.fixtures import write_synthetic_strategy_fixture, write_weights_evidence


def _write_passport(
    path: Path,
    *,
    strat_path: Path,
    card_path: Path,
    verdict: str = "PASS",
    approved_presets: list[str] | None = None,
    logic_sha256: str | None = None,
    issued_at: str = "2026-12-22T05:30:00+00:00",
    expires_at: str = "2099-03-22T05:30:00+00:00",
) -> Path:
    card = load_strategy_card(card_path)
    if logic_sha256 is None:
        src = strat_path.read_text(encoding="utf-8")
        logic_sha256 = compute_logic_sha256_from_source(src, card)
    payload = {
        "schema_version": "strategy_passport/1.0",
        "mode": "entrypoint",
        "verdict": verdict,
        "strategy_id": card.strategy_id,
        "family_id": card.effective_family_id,
        "track": card.track,
        "version": card.version,
        "orthogonality_scope": "incremental",
        "logic_sha256": logic_sha256,
        "bundle_version": "v2026.12",
        "manifest_commit": "8f0fbed",
        "trial_count": 3,
        "approved_presets": approved_presets if approved_presets is not None else ["standard_20"],
        "preset_results": {
            "standard_20": {
                "preset": "standard_20",
                "passed": verdict == "PASS",
                **write_weights_evidence(path.parent),
                "fill_ratio_50w": 0.96,
                "fill_ratio_100w": 0.98,
                "excess_cagr_2x": 0.145,
                "ann_turnover_1way": 3.2,
                "nw_alpha_ann": 0.16,
                "nw_tstat": 2.41,
                "pbo_cscv": 0.25,
                "dsr": 0.88,
                "max_corr": 0.22,
                "delta_sharpe_full": 0.12,
                "delta_mdd_full": -0.01,
                "delta_sharpe_fpe": 0.09,
            }
        },
        "recommended_weight_range": [0.05, 0.15],
        "issued_at": issued_at,
        "expires_at": expires_at,
        "rejected_presets": {},
        "reasons": [],
    }
    payload["passport_sha256"] = compute_passport_sha256(payload)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_zero_dependency_ast_gate_allows_stdlib_numpy_pandas(tmp_path: Path) -> None:
    strat_py, _ = write_synthetic_strategy_fixture(tmp_path / "fixture")
    code = strat_py.read_text(encoding="utf-8")
    assert verify_zero_external_dependencies(code) == []


def test_zero_dependency_ast_gate_blocks_framework_and_relative_imports() -> None:
    bad_code = "import numpy as np\nfrom strategy_builder.contract import StrategyContext\nfrom .helper import x\n"
    errs = verify_zero_external_dependencies(bad_code, filename="bad.py")
    assert len(errs) == 2
    assert any("strategy_builder.contract" in e for e in errs)
    assert any("relative import" in e for e in errs)


def test_export_saa_pass_generates_compliant_three_file_bundle(tmp_path: Path) -> None:
    strat_py, card_yaml = write_synthetic_strategy_fixture(
        tmp_path / "fixture", strategy_id="quality_shareholder_return_v2"
    )
    passport = _write_passport(
        tmp_path / "quality_shareholder_return_v2_passport.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="PASS",
    )
    out_dir = tmp_path / "saa_out"

    res = export_saa_package(
        strategy_path=strat_py,
        card_path=card_yaml,
        passport_path=passport,
        output_dir=out_dir,
        preset="standard_20",
        data_window="2026-05-06..2026-12-18",
        trial_ledger_hash="ledger_sha_001",
    )

    assert res.strategy_id == "quality_shareholder_return_v2"
    assert res.preset == "standard_20"
    assert res.verdict == "PASS"
    assert res.strategy_module_path.is_file()
    assert res.evidence_json_path.is_file()
    assert res.profile_module_path.is_file()

    exported_code = res.strategy_module_path.read_text(encoding="utf-8")
    assert verify_zero_external_dependencies(exported_code) == []
    assert 'SAA_STRATEGY_ID = "quality_shareholder_return_v2"' in exported_code

    profile_code = res.profile_module_path.read_text(encoding="utf-8")
    ast.parse(profile_code)
    assert "from short_alpha_admission_extensions.profile_registry import register_profile" in profile_code
    assert "from short_alpha_admission.config import register_profile" not in profile_code
    assert '@register_profile("quality_shareholder_return_v2_standard_20", source="strategy-builder")' in profile_code

    evidence = json.loads(res.evidence_json_path.read_text(encoding="utf-8"))
    assert evidence["schema_version"] == "1.0"
    assert evidence["admission_status"] == "ADMITTED"
    assert evidence["pit_contract_verified"] is True
    assert evidence["tranche_divisor"] == 2
    assert evidence["logic_sha256"] == res.logic_sha256


@pytest.mark.parametrize("start", ["2023-09-01", "2023-02-29", None, 20230901])
def test_export_preserves_only_valid_passport_history_start(tmp_path: Path, start: object) -> None:
    strategy, card = write_synthetic_strategy_fixture(tmp_path / "fixture")
    path = _write_passport(tmp_path / "passport.json", strat_path=strategy, card_path=card)
    payload = json.loads(path.read_text())
    payload["history_start"] = start
    payload["passport_sha256"] = compute_passport_sha256(payload)
    path.write_text(json.dumps(payload))
    args = dict(strategy_path=strategy, card_path=card, passport_path=path, output_dir=tmp_path)
    if start == "2023-09-01":
        result = export_saa_package(**args, data_window="2024-01-01..2026-01-01")
        evidence = json.loads(result.evidence_json_path.read_text())
        assert evidence["upstream_passport"]["history_start"] == start
    else:
        with pytest.raises(ValueError, match="history_start"):
            export_saa_package(**args)


def test_export_saa_blocks_hash_drift_and_expired_passport(tmp_path: Path) -> None:
    strat_py, card_yaml = write_synthetic_strategy_fixture(
        tmp_path / "fixture", strategy_id="quality_shareholder_return_v2"
    )
    drifted = _write_passport(
        tmp_path / "drifted_passport.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="PASS",
        logic_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="Hash drift detected"):
        export_saa_package(
            strategy_path=strat_py,
            card_path=card_yaml,
            passport_path=drifted,
            output_dir=tmp_path / "drift_out",
            preset="standard_20",
        )

    expired = _write_passport(
        tmp_path / "expired_passport.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="PASS",
        issued_at="2019-10-01T00:00:00+00:00",
        expires_at="2020-01-01T00:00:00+00:00",
    )
    with pytest.raises(ValueError, match="Passport expired"):
        export_saa_package(
            strategy_path=strat_py,
            card_path=card_yaml,
            passport_path=expired,
            output_dir=tmp_path / "exp_out",
            preset="standard_20",
            now_utc=datetime(2026, 12, 22, tzinfo=UTC),
        )


def test_export_saa_blocks_reject_passport_unless_allow_draft(tmp_path: Path) -> None:
    strat_py, card_yaml = write_synthetic_strategy_fixture(
        tmp_path / "fixture", strategy_id="quality_shareholder_return_v2"
    )
    passport = _write_passport(
        tmp_path / "quality_shareholder_return_v2_passport.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="REJECT",
        approved_presets=[],
    )
    with pytest.raises(ValueError, match="must be 'PASS'"):
        export_saa_package(
            strategy_path=strat_py,
            card_path=card_yaml,
            passport_path=passport,
            output_dir=tmp_path / "blocked",
            preset="standard_20",
        )

    res = export_saa_package(
        strategy_path=strat_py,
        card_path=card_yaml,
        passport_path=passport,
        output_dir=tmp_path / "draft_ok",
        preset="standard_20",
        allow_draft=True,
    )
    evidence = json.loads(res.evidence_json_path.read_text(encoding="utf-8"))
    assert evidence["admission_status"] == "DRAFT_NOT_ADMITTED"
    assert evidence["pit_contract_verified"] is False
    assert "@register_profile(" not in res.profile_module_path.read_text()


def test_export_current_evaluator_card_and_refuse_mutations(tmp_path: Path) -> None:
    import runpy

    import yaml

    src, path = write_synthetic_strategy_fixture(tmp_path / "case")
    raw = yaml.safe_load(path.read_text())
    fields = dict(hold_days=7, benchmark="CSI800", qualified_functions=["RETURN", "PROTECTION"],
                  implementation_form="STANDALONE", max_gross_capacity_cny=1000000.125,
                  approved_horizons=["5D"], style_groups=["value", "quality"])
    raw.update(fields)
    path.write_text(yaml.safe_dump(raw))
    passport = _write_passport(tmp_path / "pp.json", strat_path=src, card_path=path)
    out = export_saa_package(strategy_path=src, card_path=path, passport_path=passport,
                             output_dir=tmp_path / "out")
    evidence = json.loads(out.evidence_json_path.read_text())
    assert evidence["strategy_card"]["max_gross_capacity_cny"] == 1000000.12
    assert evidence["strategy_card"]["style_groups"] == ["quality", "value"]
    for key in fields:
        changed = dict(raw)
        changed.pop(key)
        if key == "implementation_form":
            changed[key] = "TIMING"
        path.write_text(yaml.safe_dump(changed))
        with pytest.raises(ValueError, match="Hash drift"):
            export_saa_package(strategy_path=src, card_path=path, passport_path=passport,
                               output_dir=tmp_path / "out")
    evaluator = pytest.importorskip("strategy_evaluation.contracts.card")
    if hasattr(evaluator.StrategyCard, "approved_horizons"):
        card = evaluator.load_strategy_card(raw)
        entry = runpy.run_path(str(src))["build_weights"]
        assert evaluator.compute_logic_sha256(entry, card) == out.logic_sha256


def test_legacy_hash_never_authorizes_new_fields(tmp_path: Path) -> None:
    src, path = write_synthetic_strategy_fixture(tmp_path / "legacy")
    old = compute_logic_sha256_from_source(src.read_text(), load_strategy_card(path), legacy_v033=True)
    pp = _write_passport(tmp_path / "pp.json", strat_path=src, card_path=path, logic_sha256=old)
    out = export_saa_package(strategy_path=src, card_path=path, passport_path=pp, output_dir=tmp_path)
    assert out.logic_sha256 == old
    path.write_text(path.read_text() + "\nhold_days: 5\n")
    with pytest.raises(ValueError, match="Hash drift"):
        export_saa_package(strategy_path=src, card_path=path, passport_path=pp, output_dir=tmp_path)


def test_cli_export_saa_e2e_and_error_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    strat_py, card_yaml = write_synthetic_strategy_fixture(
        tmp_path / "fixture", strategy_id="quality_shareholder_return_v2"
    )
    passport = _write_passport(
        tmp_path / "quality_shareholder_return_v2_passport.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="PASS",
    )
    rc = cli_main(
        [
            "export-saa",
            "--strategy",
            str(strat_py),
            "--card",
            str(card_yaml),
            "--passport",
            str(passport),
            "--preset",
            "standard_20",
            "--output-dir",
            str(tmp_path / "cli_out"),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exported"] is True
    assert payload["strategy_id"] == "quality_shareholder_return_v2"

    bad_pp = _write_passport(
        tmp_path / "bad_pp.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="PASS",
        logic_sha256="f" * 64,
    )
    rc2 = cli_main(
        [
            "export-saa",
            "--strategy",
            str(strat_py),
            "--card",
            str(card_yaml),
            "--passport",
            str(bad_pp),
            "--preset",
            "standard_20",
            "--output-dir",
            str(tmp_path / "cli_err"),
        ]
    )
    assert rc2 == 2


@pytest.mark.parametrize("field,value", [
    ("weights_path", None), ("weights_sha256", "0" * 64), ("reasons", ["rejected"]),
    ("nw_tstat", None), ("max_corr", False),
])
def test_rejects_invalid_evidence_on_other_approved_preset(
    tmp_path: Path, field: str, value: object
) -> None:
    strat, card = write_synthetic_strategy_fixture(tmp_path / "fx")
    path = _write_passport(tmp_path / "pp.json", strat_path=strat, card_path=card)
    passport = json.loads(path.read_text())
    passport["approved_presets"].append("other")
    other = {**passport["preset_results"]["standard_20"], "preset": "other", field: value}
    passport["preset_results"]["other"] = other
    passport["passport_sha256"] = compute_passport_sha256(passport)
    path.write_text(json.dumps(passport))
    with pytest.raises(ValueError, match="other"):
        export_saa_package(
            strategy_path=strat, card_path=card, passport_path=path,
            output_dir=tmp_path / "out", preset="standard_20",
        )

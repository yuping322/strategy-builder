"""Tests for SAA-compliant zero-dependency strategy package exporter."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from strategy_builder.cli import main as cli_main
from strategy_builder.saa_exporter import (
    export_saa_package,
    verify_zero_external_dependencies,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OBJ04_DIR = REPO_ROOT / "research" / "objective_04_quality_shareholder_return"


def _write_passport(path: Path, *, verdict: str = "PASS", approved_presets: list[str] | None = None) -> Path:
    payload = {
        "schema_version": "strategy_passport/1.0",
        "mode": "entrypoint",
        "verdict": verdict,
        "strategy_id": "quality_shareholder_return_v2",
        "family_id": "quality_shareholder_return",
        "track": "low_freq",
        "orthogonality_scope": "incremental",
        "logic_sha256": "698406b23b1bd3ed5bf18a95624cfbc3ab17cc2bbb5e5f49a6947b219cdb1691",
        "bundle_version": "v2026.12",
        "manifest_commit": "8f0fbed",
        "trial_count": 3,
        "approved_presets": approved_presets if approved_presets is not None else ["standard_20"],
        "preset_results": {
            "standard_20": {
                "preset": "standard_20",
                "passed": verdict == "PASS",
                "weights_sha256": "abc123def456",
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
        "issued_at": "2026-12-22T05:30:00+00:00",
        "expires_at": "2027-03-22T05:30:00+00:00",
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_zero_dependency_ast_gate_allows_stdlib_numpy_pandas() -> None:
    code = (OBJ04_DIR / "strategy.py").read_text(encoding="utf-8")
    assert verify_zero_external_dependencies(code) == []


def test_zero_dependency_ast_gate_blocks_framework_imports() -> None:
    bad_code = "import numpy as np\nfrom strategy_builder.contract import StrategyContext\n"
    errs = verify_zero_external_dependencies(bad_code, filename="bad.py")
    assert len(errs) == 1
    assert "strategy_builder.contract" in errs[0]


def test_export_saa_pass_generates_compliant_three_file_bundle(tmp_path: Path) -> None:
    passport = _write_passport(tmp_path / "quality_shareholder_return_v2_passport.json", verdict="PASS")
    out_dir = tmp_path / "saa_out"

    res = export_saa_package(
        strategy_path=OBJ04_DIR / "strategy.py",
        card_path=OBJ04_DIR / "card.yaml",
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

    # Strategy module must parse cleanly and remain strictly zero-external-dependency
    exported_code = res.strategy_module_path.read_text(encoding="utf-8")
    assert verify_zero_external_dependencies(exported_code) == []
    assert 'SAA_STRATEGY_ID = "quality_shareholder_return_v2"' in exported_code

    # Profile stub must parse cleanly and use @register_profile
    profile_code = res.profile_module_path.read_text(encoding="utf-8")
    ast.parse(profile_code)
    assert '@register_profile("quality_shareholder_return_v2_standard_20")' in profile_code

    # Evidence JSON must follow SAA schema 1.0
    evidence = json.loads(res.evidence_json_path.read_text(encoding="utf-8"))
    assert evidence["schema_version"] == "1.0"
    assert evidence["strategy_id"] == "quality_shareholder_return_v2"
    assert evidence["admission_status"] == "ADMITTED"
    assert evidence["pit_contract_verified"] is True
    assert evidence["tranche_divisor"] == 2
    assert evidence["pure_alpha_gate"]["passed"] is True
    assert evidence["capital_tier_gate"]["fill_ratio_50w"] == 0.96
    assert evidence["logic_sha256"] == res.logic_sha256


def test_export_saa_blocks_reject_passport_unless_allow_draft(tmp_path: Path) -> None:
    passport = _write_passport(
        tmp_path / "quality_shareholder_return_v2_passport.json",
        verdict="REJECT",
        approved_presets=[],
    )
    with pytest.raises(ValueError, match="must be 'PASS'"):
        export_saa_package(
            strategy_path=OBJ04_DIR / "strategy.py",
            card_path=OBJ04_DIR / "card.yaml",
            passport_path=passport,
            output_dir=tmp_path / "blocked",
            preset="standard_20",
        )

    res = export_saa_package(
        strategy_path=OBJ04_DIR / "strategy.py",
        card_path=OBJ04_DIR / "card.yaml",
        passport_path=passport,
        output_dir=tmp_path / "draft_ok",
        preset="standard_20",
        allow_draft=True,
    )
    evidence = json.loads(res.evidence_json_path.read_text(encoding="utf-8"))
    assert evidence["admission_status"] == "DRAFT_NOT_ADMITTED"
    assert evidence["pit_contract_verified"] is False


def test_cli_export_saa_e2e(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    passport = _write_passport(tmp_path / "quality_shareholder_return_v2_passport.json", verdict="PASS")
    rc = cli_main(
        [
            "export-saa",
            "--strategy",
            str(OBJ04_DIR / "strategy.py"),
            "--card",
            str(OBJ04_DIR / "card.yaml"),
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

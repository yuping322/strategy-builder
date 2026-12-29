"""Red-team audit regression tests for strategy-builder v2.4.1 frozen zero-strategy infrastructure."""

from __future__ import annotations

import ast
import importlib.util
import os
import stat
import subprocess
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from scripts.check_docs import check_docs
from scripts.check_infra_redlines import check_zero_strategy_freeze, scan_ast_redlines
from strategy_builder.cli import main as cli_main
from strategy_builder.cli import run_doctor
from strategy_builder.contract import is_safe_identifier, load_strategy_card
from strategy_builder.eval_bridge import build_strategy_eval_command
from strategy_builder.manifest_loader import (
    compute_manifest_sha256,
    load_factor_manifest,
    validate_card_against_manifest,
)
from strategy_builder.qdata_bridge import (
    QDataLakeError,
    _resolve_table_dir,
    load_flat_market_panel,
    load_qdata_table,
    resolve_qdata_root,
)
from strategy_builder.saa_exporter import export_saa_package
from strategy_builder.weight_exporter import export_target_weights
from tests.fixtures import write_synthetic_strategy_fixture
from tests.test_saa_exporter import _write_passport


def test_bug01_flat_csv_preserves_leading_zeros_in_pure_numeric_symbols(tmp_path: Path) -> None:
    """BUG-01: All-numeric 6-digit CSV symbols must not lose leading zeros."""
    csv_path = tmp_path / "pure_numeric.csv"
    csv_path.write_text(
        "date,symbol,open,close,amount\n"
        "2024-01-02,000001,10.0,10.5,50000000\n"
        "2024-01-02,002415,30.0,31.0,60000000\n"
        "2024-01-02,600000,8.0,8.2,70000000\n",
        encoding="utf-8",
    )
    panel = load_flat_market_panel(csv_path)
    assert list(panel["symbol"]) == ["000001.SZ", "002415.SZ", "600000.SH"]


def test_bug02_flat_and_qdata_fail_closed_on_missing_date_for_as_of(tmp_path: Path) -> None:
    """BUG-02: Missing date column with as_of/window must fail closed (no future-data leakage)."""
    csv_no_date = tmp_path / "no_date.csv"
    csv_no_date.write_text("dt,symbol,close\n2099-01-02,000001.SZ,10.5\n", encoding="utf-8")
    with pytest.raises(QDataLakeError, match="missing required 'date' column"):
        load_flat_market_panel(csv_no_date, as_of="2024-01-01")

    csv_with_future = tmp_path / "future.csv"
    csv_with_future.write_text(
        "date,symbol,close\n"
        "2024-01-02,000001,10.5\n"
        "2024-01-05,000001,99.9\n",
        encoding="utf-8",
    )
    clipped = load_flat_market_panel(csv_with_future, as_of="2024-01-03")
    assert len(clipped) == 1
    assert clipped["date"].max() == pd.Timestamp("2024-01-02")

    with pytest.raises(ValueError):
        load_flat_market_panel(csv_with_future, as_of="not-a-date")

    qroot = tmp_path / "qdata"
    tbl_dir = qroot / "market_data" / "meta" / "no_date_tbl"
    tbl_dir.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001.SZ"], "val": [1.0]}).to_parquet(tbl_dir / "part.parquet")
    with pytest.raises(QDataLakeError, match="missing required 'date' column"):
        load_qdata_table(qroot, "no_date_tbl", as_of="2024-01-01")


def test_bug03_eval_bridge_whitespace_qdata_root_falls_back_to_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """BUG-03: Whitespace-only qdata_root/market_data_path must not bypass env fallback or fail-closed check."""
    d2 = tmp_path / "q2"
    monkeypatch.setenv("QDATA_ROOT", "   ")
    monkeypatch.setenv("QDATA_MARKET_DATA_DIR", str(d2))
    assert resolve_qdata_root() == d2

    cmd = build_strategy_eval_command(
        entrypoint="pkg.mod:fn",
        card_path="card.yaml",
        qdata_root="   ",
    )
    assert "--qdata-root" in cmd
    assert str(d2) in cmd

    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.delenv("QDATA_MARKET_DATA_DIR", raising=False)
    with pytest.raises(ValueError, match="Specify qdata_root or market_data_path"):
        build_strategy_eval_command(
            entrypoint="pkg.mod:fn",
            card_path="card.yaml",
            qdata_root="   ",
            market_data_path="  ",
        )


def test_bug04_saa_export_passes_ruff_ast_and_dynamic_saa_registry_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-04: Exported SAA strategy & profile must pass AST, ruff, and live @register_profile loading."""
    strat_py, card_yaml = write_synthetic_strategy_fixture(
        tmp_path / "fixture", strategy_id="redteam_saa_demo"
    )
    passport = _write_passport(
        tmp_path / "redteam_saa_demo_passport.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="PASS",
    )
    res = export_saa_package(
        strategy_path=strat_py,
        card_path=card_yaml,
        passport_path=passport,
        output_dir=tmp_path / "saa_out",
        preset="standard_20",
    )

    profile_text = res.profile_module_path.read_text(encoding="utf-8")
    ast.parse(profile_text)
    assert "from short_alpha_admission_extensions.profile_registry import register_profile" in profile_text
    assert "def build_profile(project_root=None) -> dict[str, object]:" in profile_text

    ruff_proc = subprocess.run(
        [
            "ruff",
            "check",
            "--select",
            "E,F,I,W,B,UP",
            str(res.strategy_module_path),
            str(res.profile_module_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ruff_proc.returncode == 0, ruff_proc.stdout + ruff_proc.stderr

    # Simulate SAA runtime loading via short_alpha_admission_extensions.profile_registry
    registered: dict[str, object] = {}
    pkg_mod = types.ModuleType("short_alpha_admission_extensions")
    reg_mod = types.ModuleType("short_alpha_admission_extensions.profile_registry")

    def _register_profile(name: str, *, source: str):  # type: ignore[no-untyped-def]
        assert source == "strategy-builder"
        def _deco(fn):  # type: ignore[no-untyped-def]
            registered[name] = fn(tmp_path)
            assert registered[name] == fn()
            return fn

        return _deco

    reg_mod.register_profile = _register_profile  # type: ignore[attr-defined]
    pkg_mod.profile_registry = reg_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "short_alpha_admission_extensions", pkg_mod)
    monkeypatch.setitem(sys.modules, "short_alpha_admission_extensions.profile_registry", reg_mod)

    spec = importlib.util.spec_from_file_location("loaded_saa_profile", res.profile_module_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "redteam_saa_demo_standard_20" in registered


def test_bug05_deterministic_byte_identical_saa_and_weights_exports(tmp_path: Path) -> None:
    """BUG-05: Identical inputs exported twice must produce byte-for-byte identical UTF-8 outputs."""
    strat_py, card_yaml = write_synthetic_strategy_fixture(
        tmp_path / "fixture", strategy_id="det_demo_strat"
    )
    passport = _write_passport(
        tmp_path / "det_demo_strat_passport.json",
        strat_path=strat_py,
        card_path=card_yaml,
        verdict="PASS",
    )
    r1 = export_saa_package(
        strategy_path=strat_py,
        card_path=card_yaml,
        passport_path=passport,
        output_dir=tmp_path / "out1",
        preset="standard_20",
    )
    r2 = export_saa_package(
        strategy_path=strat_py,
        card_path=card_yaml,
        passport_path=passport,
        output_dir=tmp_path / "out2",
        preset="standard_20",
    )
    assert r1.strategy_module_path.read_bytes() == r2.strategy_module_path.read_bytes()
    assert r1.profile_module_path.read_bytes() == r2.profile_module_path.read_bytes()
    assert r1.evidence_json_path.read_bytes() == r2.evidence_json_path.read_bytes()

    df = pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-02", "2025-01-03"],
            "symbol": ["000001.SZ", "600000.SH", "000001.SZ"],
            "weight": [0.4, 0.6, 1.0],
        }
    )
    w1 = export_target_weights(df, strategy_id="det_demo_strat", preset_name="base", output_dir=tmp_path / "w1")
    w2 = export_target_weights(df, strategy_id="det_demo_strat", preset_name="base", output_dir=tmp_path / "w2")
    assert w1.parquet_path.read_bytes() == w2.parquet_path.read_bytes()
    assert w1.meta_path.read_bytes() == w2.meta_path.read_bytes()


def test_bug06_and_bug07_redline_scripts_catch_strategies_nested_dirs_and_linux_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-06 & BUG-07: check_docs catches strategies/, check_infra_redlines catches nested dirs and /home/<user>/."""
    (tmp_path / "docs").mkdir()
    for rel in ("README.md", "AGENTS.md", "docs/ARCHITECTURE_V2.md", "docs/MIGRATION_CHECKLIST_FROM_V1.md"):
        (tmp_path / rel).write_text(
            "strategy-evaluation quant-data-platform short_alpha_admission_extensions\n",
            encoding="utf-8",
        )
    (tmp_path / "src" / "strategy_builder").mkdir(parents=True)

    # check_docs must reject strategies/
    (tmp_path / "strategies").mkdir()
    doc_errs = check_docs(tmp_path)
    assert any("strategies" in e for e in doc_errs)
    (tmp_path / "strategies").rmdir()

    # check_zero_strategy_freeze must reject nested src/strategy_builder/strategies/
    nested = tmp_path / "src" / "strategy_builder" / "strategies"
    nested.mkdir()
    freeze_errs = check_zero_strategy_freeze(tmp_path)
    assert any("strategies" in e for e in freeze_errs)
    nested.rmdir()

    # scan_ast_redlines must catch hardcoded Linux /home/<user>/ paths
    bad_file = tmp_path / "src" / "strategy_builder" / "leak.py"
    bad_file.write_text('DATA_DIR = "/home/ubuntu/private_data"\n', encoding="utf-8")
    ast_errs = scan_ast_redlines(tmp_path)
    assert any("hardcoded personal/local path" in e for e in ast_errs)

    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.delenv("QDATA_MARKET_DATA_DIR", raising=False)
    assert run_doctor(repo_root=tmp_path)["healthy"] is True


def test_bug08_and_bug09_fail_closed_abnormal_inputs_and_readonly_dir(tmp_path: Path) -> None:
    """BUG-08 & BUG-09: Empty factor manifest, tampered SHA-256, invalid/newline/dot identifiers, and read-only output dir."""
    # 1. Trailing newline identifier bypass blocked
    assert is_safe_identifier("valid_strat_1") is True
    assert is_safe_identifier("my_strat\n") is False
    assert is_safe_identifier("../escape") is False
    assert is_safe_identifier("a/b") is False

    # 2. _resolve_table_dir rejects "." and whitespace
    qroot = tmp_path / "qroot"
    (qroot / "market_data").mkdir(parents=True)
    for bad_tbl in (".", "..", " stock_daily", "stock_daily\n", "a/b"):
        with pytest.raises(QDataLakeError, match="Invalid qdata table_name"):
            _resolve_table_dir(qroot, bad_tbl)

    # 3. Empty factor manifest fails closed for factor-origin card
    _, card_yaml = write_synthetic_strategy_fixture(
        tmp_path / "fix", strategy_id="factor_fail_closed"
    )
    card = load_strategy_card(card_yaml)
    empty_mf = load_factor_manifest({"factor_compute_commit": "ca893e4", "factor_evaluation_commit": "abcde12", "generated_at": "2026-12-27T00:00:00Z", "schema_version": "factor_manifest/1.1", "factors": {}}, require_sha256=False)
    val_res = validate_card_against_manifest(card, empty_mf)
    assert val_res.passed is False
    assert any("not found in admitted_factors_manifest.json" in r for r in val_res.reasons)

    # 4. Tampered manifest SHA-256 fails closed
    raw_mf: dict[str, object] = {
                                    "factor_compute_commit": "ca893e4",
                                    "factor_evaluation_commit": "abcde12",
                                    "generated_at": "2026-12-27T00:00:00Z",
        "schema_version": "factor_manifest/1.1",
        "factors": {
            "f_quality": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}
        },
    }
    raw_mf["manifest_sha256"] = compute_manifest_sha256(raw_mf)
    assert load_factor_manifest(raw_mf).factors["f_quality"].direction == 1
    raw_mf["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Manifest tamper detected"):
        load_factor_manifest(raw_mf)

    # 5. Read-only output directory fails closed (non-root)
    if os.geteuid() != 0:
        strat_py, card_yaml2 = write_synthetic_strategy_fixture(
            tmp_path / "ro_fix", strategy_id="ro_demo_strat"
        )
        passport = _write_passport(
            tmp_path / "ro_demo_strat_passport.json",
            strat_path=strat_py,
            card_path=card_yaml2,
            verdict="PASS",
        )
        ro_dir = tmp_path / "readonly_out"
        ro_dir.mkdir()
        ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            rc = cli_main(
                [
                    "export-saa",
                    "--strategy",
                    str(strat_py),
                    "--card",
                    str(card_yaml2),
                    "--passport",
                    str(passport),
                    "--preset",
                    "standard_20",
                    "--output-dir",
                    str(ro_dir),
                ]
            )
            assert rc == 2
        finally:
            ro_dir.chmod(stat.S_IRWXU)

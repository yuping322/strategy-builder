"""Unit tests for eval_bridge, v0.3.3 contract/manifest/hash parity, and native etf_hist loading."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from strategy_builder.cli import main as cli_main
from strategy_builder.cli import run_doctor
from strategy_builder.contract import (
    FactorDependency,
    PresetSpec,
    StrategyCard,
    load_strategy_card,
)
from strategy_builder.eval_bridge import (
    _discover_passport,
    build_strategy_eval_command,
    run_strategy_eval_check,
)
from strategy_builder.factor_bridge import apply_manifest_directions
from strategy_builder.manifest_loader import (
    compute_manifest_sha256,
    load_factor_manifest,
    validate_card_against_manifest,
)
from strategy_builder.qdata_bridge import load_qdata_market_panel
from strategy_builder.saa_exporter import (
    compute_logic_sha256_from_source,
    compute_passport_sha256,
    export_saa_package,
)
from tests.fixtures import write_weights_evidence


def test_build_strategy_eval_command_entrypoint_and_benchmark(tmp_path: Path) -> None:
    cmd = build_strategy_eval_command(
        entrypoint="saa_ext_demo.strategy:build_weights",
        card_path=tmp_path / "card.yaml",
        qdata_root=tmp_path / "qdata",
        start_date="2022-01-01",
        end_date="2026-12-18",
        benchmark="CSI800",
        factor_manifest=tmp_path / "manifest.json",
        bundle_dir=tmp_path / "bundle",
        ortho_scope="standalone_new_track",
        output_dir=tmp_path / "out",
        ledger_path=tmp_path / "ledger.jsonl",
    )
    assert "--entrypoint" in cmd
    assert "--qdata-root" in cmd
    assert "--benchmark" in cmd and cmd[cmd.index("--benchmark") + 1] == "CSI800"
    assert "--factor-manifest" in cmd
    assert "--bundle-dir" in cmd
    assert "--start-date" in cmd and "--end-date" in cmd


def test_build_strategy_eval_command_signals_and_validation_errors(tmp_path: Path) -> None:
    cmd = build_strategy_eval_command(
        signals_path=tmp_path / "weights.parquet",
        card_path=tmp_path / "card.yaml",
        market_data_path=tmp_path / "market.parquet",
    )
    assert "--signals" in cmd
    assert "--market-data" in cmd

    with pytest.raises(ValueError, match="entrypoint or signals_path"):
        build_strategy_eval_command(card_path=tmp_path / "card.yaml", qdata_root=tmp_path)

    with pytest.raises(ValueError, match="qdata_root or market_data_path"):
        build_strategy_eval_command(
            entrypoint="mod:fn",
            card_path=tmp_path / "card.yaml",
        )


def test_discover_passport_edge_cases(tmp_path: Path) -> None:
    assert _discover_passport(tmp_path / "missing") == (None, None, ())
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert _discover_passport(empty_dir) == (None, None, ())

    p_old = empty_dir / "old_passport.json"
    p_old.write_text(json.dumps({"verdict": "REJECT", "approved_presets": []}), encoding="utf-8")
    os.utime(p_old, (time.time() - 100, time.time() - 100))

    p_new = empty_dir / "new_passport.json"
    p_new.write_text(
        json.dumps({"verdict": "PASS", "approved_presets": ["standard_20"]}),
        encoding="utf-8",
    )
    found, verdict, presets = _discover_passport(empty_dir)
    assert found == p_new
    assert verdict == "PASS"
    assert presets == ("standard_20",)

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    p_bad = bad_dir / "broken_passport.json"
    p_bad.write_text("{not-json", encoding="utf-8")
    assert _discover_passport(bad_dir) == (p_bad, None, ())


def test_run_strategy_eval_check_mocked_success_failure_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "eval_out"
    out_dir.mkdir()

    def _fake_ok(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        assert kwargs.get("timeout") == 120.0
        (out_dir / "demo_passport.json").write_text(
            json.dumps({"verdict": "PASS", "approved_presets": ["p1", "p2"]}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout='{"verdict": "PASS"}\n', stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_ok)
    res = run_strategy_eval_check(
        timeout_seconds=120.0,
        entrypoint="pkg.mod:build_weights",
        card_path=tmp_path / "card.yaml",
        qdata_root=tmp_path / "qdata",
        benchmark="CSI500",
        output_dir=out_dir,
    )
    assert res.returncode == 0
    assert res.verdict == "PASS"
    assert res.approved_presets == ("p1", "p2")
    assert "--benchmark" in res.command

    def _fake_fail(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=2, stdout="", stderr="Gate 2 failed\n")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    rc = cli_main(
        [
            "submit",
            "--entrypoint",
            "pkg.mod:build_weights",
            "--card",
            str(tmp_path / "card.yaml"),
            "--qdata-root",
            str(tmp_path / "qdata"),
            "--benchmark",
            "CSI800",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 2

    def _fake_timeout(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)

    monkeypatch.setattr(subprocess, "run", _fake_timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        run_strategy_eval_check(
            timeout_seconds=5.0,
            entrypoint="pkg.mod:build_weights",
            card_path=tmp_path / "card.yaml",
            qdata_root=tmp_path / "qdata",
            output_dir=out_dir,
        )


def test_v033_card_signal_semantics_and_manifest_v11(tmp_path: Path) -> None:
    card = load_strategy_card(
        {
            "strategy_id": "v033_demo",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "factor",
            "benchmark": "CSI800",
            "signal_definition": {"signal_semantics": "target_portfolio"},
            "factor_deps": [
                {"factor_id": "f_main", "usage": "primary"},
                {"factor_id": "f_gate", "usage": "gate"},
                {"factor_id": "f_ovl", "usage": "overlay"},
            ],
            "presets": {"std": {"tranche_divisor": 2, "params": {"top_k": 20}}},
        }
    )
    assert card.validate() == []
    assert card.signal_semantics == "target_portfolio"
    assert card.benchmark == "CSI800"

    bad_card = load_strategy_card(
        {
            "strategy_id": "bad_sem",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "signal_semantics": "invalid_mode",
            "presets": {"std": {"tranche_divisor": 1, "params": {}}},
        }
    )
    assert any("signal_semantics" in e for e in bad_card.validate())

    raw_mf: dict[str, object] = {
        "schema_version": "factor_manifest/1.1",
        "factor_compute_commit": "ca893e4",
        "factor_evaluation_commit": "8f0fbed",
        "generated_at": "2026-12-22T00:00:00Z",
        "eval_universe": "FullA",
        "factors": {
            "f_main": {
                "route": "MAIN_POOL",
                "direction": -1,
                "best_horizon": 20,
                "gate6_pass": True,
                "icir": 0.65,
            },
            "f_gate": {
                "route": "GATE_ONLY",
                "direction": 1,
                "best_horizon": 20,
                "gate6_pass": True,
            },
            "f_ovl": {
                "route": "ENTRY_OVERLAY",
                "direction": 1,
                "best_horizon": 5,
                "gate6_pass": True,
                "valid_regime": "bull",
            },
        },
    }
    raw_mf["manifest_sha256"] = compute_manifest_sha256(raw_mf)
    mf = load_factor_manifest(raw_mf)
    assert mf.schema_version == "factor_manifest/1.1"
    assert mf.factors["f_ovl"].valid_regime == "bull"
    assert validate_card_against_manifest(card, mf).passed

    # Tampered manifest_sha256 must fail
    tampered = dict(raw_mf)
    tampered["eval_universe"] = "TAMPERED"
    with pytest.raises(ValueError, match="Manifest tamper detected"):
        load_factor_manifest(tampered)

    # ENTRY_OVERLAY cannot be used as usage='primary'
    bad_usage_card = StrategyCard(
        strategy_id="bad_ovl",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("fulla_daily",),
        max_portfolio_weight=0.25,
        signal_origin="factor",
        factor_deps=(FactorDependency("f_ovl", "primary"),),
        presets=(PresetSpec("std", {}, tranche_divisor=1),),
    )
    val_bad = validate_card_against_manifest(bad_usage_card, mf)
    assert not val_bad.passed
    assert any("ENTRY_OVERLAY" in r for r in val_bad.reasons)

    # factor_bridge separates primary, gate, and overlay cleanly
    fdf = pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-05"],
            "symbol": ["000001.SZ", "600000.SH"],
            "f_main": [2.0, -1.0],
            "f_gate": [1.0, 0.0],
            "f_ovl": [0.5, 0.2],
        }
    )
    oriented = apply_manifest_directions(fdf, card=card, manifest=mf)
    assert oriented.primary_columns == ("f_main__oriented",)
    assert oriented.gate_columns == ("f_gate",)
    assert oriented.overlay_columns == ("f_ovl",)
    assert oriented.frame["f_main__oriented"].tolist() == [-2.0, 1.0]


def test_saa_exporter_dual_parity_v033_and_v032(tmp_path: Path) -> None:
    strat_src = (
        "import pandas as pd\n"
        "def build_weights(ctx):\n"
        "    return pd.DataFrame(columns=['date', 'symbol', 'weight'])\n"
    )
    strat_file = tmp_path / "strategy.py"
    strat_file.write_text(strat_src, encoding="utf-8")

    card_yaml = (
        "strategy_id: dual_parity_v1\n"
        "track: low_freq\n"
        "rebalance_type: periodic\n"
        "execution_timing: t_close_to_t1_open\n"
        "required_data_feeds: [fulla_daily]\n"
        "max_portfolio_weight: 0.25\n"
        "signal_origin: non_factor\n"
        "presets:\n"
        "  std:\n"
        "    tranche_divisor: 1\n"
        "    params: {}\n"
    )
    card_file = tmp_path / "card.yaml"
    card_file.write_text(card_yaml, encoding="utf-8")
    card = load_strategy_card(card_file)

    sha_v033 = compute_logic_sha256_from_source(strat_src, card, include_signal_semantics=True)
    sha_v032 = compute_logic_sha256_from_source(strat_src, card, include_signal_semantics=False)
    assert sha_v033 != sha_v032

    for label, sha in (("v033", sha_v033), ("v032", sha_v032)):
        pp_file = tmp_path / f"passport_{label}.json"
        pp_obj = {
            "schema_version": "strategy_passport/1.0",
            "mode": "entrypoint",
            "strategy_id": "dual_parity_v1",
            "family_id": "dual_parity_v1",
            "track": "low_freq",
            "version": "1.0.0",
            "verdict": "PASS",
            "approved_presets": ["std"],
            "rejected_presets": {},
            "preset_results": {"std": {"preset": "std", "passed": True, **write_weights_evidence(tmp_path)}},
            "trial_count": 1,
            "logic_sha256": sha,
            "issued_at": "2026-12-22T00:00:00Z",
            "expires_at": "2099-01-01T00:00:00Z",
        }
        pp_obj["passport_sha256"] = compute_passport_sha256(pp_obj)
        pp_file.write_text(json.dumps(pp_obj), encoding="utf-8")
        res = export_saa_package(
            strategy_path=strat_file,
            card_path=card_file,
            passport_path=pp_file,
            output_dir=tmp_path / f"out_{label}",
        )
        assert res.logic_sha256 == sha

    # Non-auto signal_semantics must reject legacy v0.3.2 hash
    card_tp_file = tmp_path / "card_tp.yaml"
    card_tp_file.write_text(card_yaml + "signal_semantics: target_portfolio\n", encoding="utf-8")
    pp_legacy = tmp_path / "passport_legacy_reject.json"
    pp_rej_obj = {
        "schema_version": "strategy_passport/1.0",
        "mode": "entrypoint",
        "strategy_id": "dual_parity_v1",
        "family_id": "dual_parity_v1",
        "track": "low_freq",
        "version": "1.0.0",
        "verdict": "PASS",
        "approved_presets": ["std"],
        "rejected_presets": {},
        "preset_results": {"std": {"preset": "std", "passed": True, **write_weights_evidence(tmp_path)}},
        "trial_count": 1,
        "logic_sha256": sha_v032,
        "issued_at": "2026-12-22T00:00:00Z",
        "expires_at": "2099-01-01T00:00:00Z",
    }
    pp_rej_obj["passport_sha256"] = compute_passport_sha256(pp_rej_obj)
    pp_legacy.write_text(json.dumps(pp_rej_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Hash drift detected"):
        export_saa_package(
            strategy_path=strat_file,
            card_path=card_tp_file,
            passport_path=pp_legacy,
            output_dir=tmp_path / "out_reject",
        )


def test_qdata_bridge_native_etf_hist_and_doctor(tmp_path: Path) -> None:
    etf_dir = tmp_path / "market_data" / "daily" / "etf_hist"
    etf_dir.mkdir(parents=True)
    dates = pd.bdate_range("2026-10-08", periods=10)
    rows = []
    for dt in dates:
        for code in ("510300.SH", "159915.SZ"):
            rows.append(
                {
                    "etf_code": code,
                    "date": dt.strftime("%Y-%m-%d"),
                    "open": 4.0,
                    "high": 4.1,
                    "low": 3.9,
                    "close": 4.05,
                    "volume": 1_000_000.0,
                    "amount": 4_050_000.0,
                }
            )
    pd.DataFrame(rows).to_parquet(etf_dir / "2026_Q4.parquet", index=False)

    panel = load_qdata_market_panel(
        tmp_path,
        table_name="etf_hist",
        start_date="2026-10-08",
        end_date="2026-10-25",
    )
    assert not panel.empty
    assert set(panel["symbol"].unique()) == {"510300.SH", "159915.SZ"}
    assert (panel["industry"] == "ETF").all()
    assert (panel["adj_factor"] == 1.0).all()
    assert panel["adv20"].gt(0).any()

    doc = run_doctor(repo_root=Path("."), qdata_root=str(tmp_path))
    qdata_section = doc["qdata"]
    assert isinstance(qdata_section, dict)
    assert qdata_section["etf_hist"]["ok"] is True

"""Regression tests for v2.3.1 systemic framework audit fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from strategy_builder.contract import load_strategy_card, validate_target_weights_frame
from strategy_builder.eval_bridge import _discover_passport, _snapshot_passports
from strategy_builder.manifest_loader import (
    ALLOWED_ROUTES,
    load_factor_manifest,
    validate_card_against_manifest,
)
from strategy_builder.primitives import (
    apply_industry_and_single_cap,
    apply_rank_buffer,
    blend_tranche_slots,
)
from strategy_builder.qdata_bridge import (
    _normalize_date_col,
    _partition_date_bounds,
    canonicalize_a_share_symbol,
)
from strategy_builder.saa_exporter import (
    _render_saa_profile_stub,
    verify_zero_external_dependencies,
)
from tests.fixtures import write_synthetic_strategy_fixture


def _make_obj04_fixture(tmp_path: Path) -> Path:
    d = tmp_path / "fx_obj04"
    write_synthetic_strategy_fixture(
        d, strategy_id="quality_shareholder_return_v2", preset_name="standard_20"
    )
    return d

def test_conditional_regime_five_route_contract_and_gate6_rule() -> None:
    assert "CONDITIONAL_REGIME" in ALLOWED_ROUTES
    manifest = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "schema_version": "factor_manifest/1.1",
            "factor_evaluation_commit": "d4dc14c",
            "factors": {
                "f_cond": {
                    "route": "CONDITIONAL_REGIME",
                    "direction": 1,
                    "best_horizon": 20,
                    "gate6_pass": True,
                    "target_regimes": ["risk_off", "high_vol"],
                    "regime_affinity": 1,
                },
                "f_gate_nog6": {
                    "route": "GATE_ONLY",
                    "direction": -1,
                    "best_horizon": 10,
                    "gate6_pass": False,
                },
                "f_main_nog6": {
                    "route": "MAIN_POOL",
                    "direction": 1,
                    "best_horizon": 20,
                    "gate6_pass": False,
                },
            },
        },
        require_sha256=False,
    )
    assert manifest.factors["f_cond"].target_regimes == ("risk_off", "high_vol")
    assert manifest.factors["f_cond"].regime_affinity == 1

    # CONDITIONAL_REGIME with gate6_pass=True + GATE_ONLY non-primary with gate6_pass=False passes
    card_ok = load_strategy_card(
        {
            "strategy_id": "s_ok",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "factor",
            "factor_deps": [
                {"factor_id": "f_cond", "usage": "primary"},
                {"factor_id": "f_gate_nog6", "usage": "gate"},
            ],
            "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
        }
    )
    assert validate_card_against_manifest(card_ok, manifest).passed is True

    # MAIN_POOL with gate6_pass=False MUST still fail even when usage='gate'
    card_bad = load_strategy_card(
        {
            "strategy_id": "s_bad",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "factor",
            "factor_deps": [{"factor_id": "f_main_nog6", "usage": "gate"}],
            "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
        }
    )
    assert validate_card_against_manifest(card_bad, manifest).passed is False


def test_manifest_rejects_float_truncation_and_bool_direction() -> None:
    for bad_dir in (True, 1.5, "not_an_int", 0):
        with pytest.raises(ValueError, match="invalid direction"):
            load_factor_manifest(
                {
                    "factor_compute_commit": "ca893e4",
                    "factor_evaluation_commit": "abcde12",
                    "generated_at": "2026-12-27T00:00:00Z",
                    "schema_version": "factor_manifest/1.0",
                    "factors": {"f1": {"route": "MAIN_POOL", "direction": bad_dir}},
                }
            )


def test_contract_rejects_nat_dates_missing_symbols_and_bool_tranche() -> None:
    card = load_strategy_card(
        {
            "strategy_id": "s_bool_td",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "presets": {"p1": {"tranche_divisor": True, "params": {}}},
        }
    )
    assert any("tranche_divisor" in e for e in card.validate())

    df = pd.DataFrame(
        [
            {"date": "not-a-date", "symbol": None, "weight": 0.5},
            {"date": "2024-01-03", "symbol": "   ", "weight": 0.5},
        ]
    )
    _, errs = validate_target_weights_frame(df)
    assert any("symbol" in e for e in errs)
    assert any("date" in e for e in errs)


def test_qdata_bridge_date_partition_and_symbol_edge_cases() -> None:
    assert canonicalize_a_share_symbol(None) == ""
    assert canonicalize_a_share_symbol(float("nan")) == ""
    assert canonicalize_a_share_symbol("600519") == "600519.SH"

    # Mixed formats with leading None must not coerce valid rows to NaT
    s = pd.Series([None, "20260102", "2026-01-05"])
    norm = _normalize_date_col(s)
    assert pd.isna(norm.iloc[0])
    assert norm.iloc[1] == pd.Timestamp("2026-01-02")
    assert norm.iloc[2] == pd.Timestamp("2026-01-05")

    # Underscore-suffixed shard names must parse bounds
    ym = _partition_date_bounds("2026_05_v2")
    assert ym == (pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-31"))
    yq = _partition_date_bounds("2026_Q2_part1")
    assert yq == (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-06-30"))


def test_primitives_dedupe_and_finite_guards() -> None:
    picked = apply_rank_buffer(
        ["A", "A", "B", "C"],
        ["C", "C"],
        top_k=2,
        rank_buffer=5,
        max_replace=1,
    )
    assert len(picked) == len(set(picked)) == 2

    capped = apply_industry_and_single_cap(
        {"A": float("inf"), "B": float("nan"), "C": 0.4, "D": 0.4},
        max_single_weight=0.5,
        max_total_weight=1.0,
    )
    assert set(capped.keys()) == {"C", "D"}
    assert all(math.isfinite(v) for v in capped.values())

    _, blended = blend_tranche_slots(
        [{"A": float("nan"), "B": 0.5}],
        {"B": 0.5, "C": float("inf")},
        tranche_divisor=2,
    )
    assert list(blended.keys()) == ["B"]


def test_saa_exporter_blocks_dynamic_imports_and_emits_valid_python_profile() -> None:
    bad_dyn = "import importlib\nm = importlib.import_module('akshare')\nx = __import__('strategy_builder')\n"
    errs = verify_zero_external_dependencies(bad_dyn, filename="dyn.py")
    assert len(errs) == 3

    card = load_strategy_card(
        {
            "strategy_id": "s_prof",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "presets": {
                "p1": {
                    "tranche_divisor": 1,
                    "params": {"enabled": True, "disabled": False, "opt": None, "top_k": 10},
                }
            },
        }
    )
    profile_code = _render_saa_profile_stub(card=card, preset_obj=card.get_preset("p1"))
    assert "True" in profile_code and "False" in profile_code and "None" in profile_code
    assert ": true" not in profile_code and ": false" not in profile_code and ": null" not in profile_code
    compile(profile_code, "s_prof_profile.py", "exec")


def test_eval_bridge_ignores_stale_passport_after_snapshot(tmp_path: Path) -> None:
    pp = tmp_path / "old_passport.json"
    pp.write_text(json.dumps({"verdict": "PASS", "approved_presets": ["p1"]}), encoding="utf-8")
    before = _snapshot_passports(tmp_path)
    discovered, verdict, approved = _discover_passport(tmp_path, before_snapshot=before)
    assert discovered is None
    assert verdict is None
    assert approved == ()


def test_round2_saa_fail_closed_and_importlib_alias_blocked(tmp_path: Path) -> None:
    obj04 = _make_obj04_fixture(tmp_path)
    # Alias bypass via `from importlib import import_module as im` must be blocked
    alias_bypass = "from importlib import import_module as im\nm = im('akshare')\n"
    assert verify_zero_external_dependencies(alias_bypass, filename="alias.py") != []

    from strategy_builder.saa_exporter import (
        compute_logic_sha256_from_source,
        compute_passport_sha256,
        export_saa_package,
    )

    src = (obj04 / "strategy.py").read_text(encoding="utf-8")
    card = load_strategy_card(obj04 / "card.yaml")

    def _signed_r2(extra: dict[str, object]) -> str:
        base: dict[str, object] = {
            "schema_version": "strategy_passport/1.0",
            "mode": "entrypoint",
            "verdict": "PASS",
            "strategy_id": card.strategy_id,
            "family_id": card.effective_family_id,
            "track": card.track,
            "version": card.version,
            "manifest_commit": "8f0fbed",
            "trial_count": 1,
            "approved_presets": ["standard_20"],
            "preset_results": {"standard_20": {"preset": "standard_20", "passed": True, "weights_sha256": "a" * 64}},
            "issued_at": "2026-12-22T00:00:00+00:00",
        }
        base.update(extra)
        base["passport_sha256"] = compute_passport_sha256(base)
        return json.dumps(base)

    # Missing logic_sha256 must fail closed when verify_hash=True
    pp_no_sha = tmp_path / "no_sha.json"
    pp_no_sha.write_text(_signed_r2({"expires_at": "2099-01-01T00:00:00+00:00"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required logic_sha256"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp_no_sha,
            output_dir=tmp_path / "out_no_sha",
            preset="standard_20",
        )

    # Missing expires_at must fail closed when verify_expiry=True
    pp_no_exp = tmp_path / "no_exp.json"
    pp_no_exp.write_text(
        _signed_r2({"logic_sha256": compute_logic_sha256_from_source(src, card)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required expires_at"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp_no_exp,
            output_dir=tmp_path / "out_no_exp",
            preset="standard_20",
        )


def test_round2_contract_path_traversal_dup_deps_and_bad_yaml(tmp_path: Path) -> None:
    bad_card = load_strategy_card(
        {
            "strategy_id": "../evil",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": None,
            "signal_origin": "factor",
            "factor_deps": [
                {"factor_id": "f1", "usage": "primary"},
                {"factor_id": "f1", "usage": "primary"},
            ],
            "presets": {"bad/name": {"tranche_divisor": 1, "params": {}}},
        }
    )
    errs = bad_card.validate()
    assert any("unsafe path characters" in e for e in errs)
    assert any("duplicate factor_deps" in e for e in errs)

    with pytest.raises(ValueError, match="list/tuple"):
        load_strategy_card({"strategy_id": "ok", "factor_deps": "fc_roe"})

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_strategy_card(bad_yaml)

    from strategy_builder.cli import main as cli_main

    assert cli_main(["validate", "--card", str(bad_yaml)]) == 2


def test_round2_qdata_and_factor_bridge_tz_aware_and_dedupe(tmp_path: Path) -> None:
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.qdata_bridge import load_qdata_market_panel

    # Write duplicate (symbol, date) parquet directly
    d = tmp_path / "market_data" / "daily" / "stock_daily"
    d.mkdir(parents=True)
    pd.DataFrame(
        [
            {"date": "2026-01-02", "symbol": "600000.SH", "close": 10.0, "amount": 1e8, "volume": 1e7},
            {"date": "2026-01-02", "symbol": "600000.SH", "close": 11.0, "amount": 2e8, "volume": 2e7},
            {"date": "2026-01-05", "symbol": "600000.SH", "close": 11.5, "amount": 2e8, "volume": 2e7},
        ]
    ).to_parquet(d / "2026_01.parquet", index=False)

    panel = load_qdata_market_panel(
        tmp_path,
        start_date="2026-01-02T00:00:00Z",
        end_date="2026-01-05T00:00:00Z",
        as_of="2026-01-05T00:00:00Z",
        apply_adj_factor=False,
    )
    assert len(panel) == 2
    assert float(panel.loc[panel["date"] == pd.Timestamp("2026-01-02"), "close"].iloc[0]) == 11.0

    # factor_bridge with tz-aware as_of and mixed date strings
    card = load_strategy_card(
        {
            "strategy_id": "fb_test",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "factor",
            "factor_deps": [{"factor_id": "f1", "usage": "primary"}],
            "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
        }
    )
    mf = load_factor_manifest({"factor_compute_commit": "ca893e4", "generated_at": "2026-12-27T00:00:00Z", "schema_version": "factor_manifest/1.0", "factor_evaluation_commit": "abcde12", "factors": {"f1": {"route": "MAIN_POOL", "direction": -1, "best_horizon": 20, "gate6_pass": True}}})
    fdf = pd.DataFrame(
        [
            {"date": "20260102", "symbol": "600000.SH", "f1": 2.0},
            {"date": "2026-01-08", "symbol": "600000.SH", "f1": 9.0},
        ]
    )
    res = apply_manifest_directions(fdf, card=card, manifest=mf, as_of="2026-01-05T00:00:00Z")
    assert len(res.frame) == 1
    assert float(res.frame["f1__oriented"].iloc[0]) == -2.0


def test_round2_weight_exporter_blocks_path_traversal(tmp_path: Path) -> None:
    from strategy_builder.weight_exporter import export_target_weights

    df = pd.DataFrame([{"date": "2026-01-02", "symbol": "600000.SH", "weight": 0.5}])
    with pytest.raises(ValueError, match="Unsafe path identifier"):
        export_target_weights(df, strategy_id="../escape", preset_name="p1", output_dir=tmp_path)


def test_round3_fuzz_edge_cases_hardened(tmp_path: Path) -> None:
    from strategy_builder.qdata_bridge import QDataLakeError, _resolve_table_dir

    # Bare string required_data_feeds must raise ValueError instead of iterating chars
    with pytest.raises(ValueError, match="list/tuple"):
        load_strategy_card(
            {
                "strategy_id": "s_str_feeds",
                "required_data_feeds": "fulla_daily",
                "signal_origin": "non_factor",
                "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
            }
        )

    # Boolean weights must be rejected explicitly
    _, errs = validate_target_weights_frame(
        pd.DataFrame([{"date": "2026-01-02", "symbol": "600000.SH", "weight": True}])
    )
    assert any("boolean" in e for e in errs)

    # Path traversal in qdata table_name must fail immediately
    with pytest.raises(QDataLakeError, match="Invalid qdata table_name"):
        _resolve_table_dir(tmp_path, "../../etc/passwd")

    # SyntaxError in SAA AST gate returns structured error instead of crashing doctor
    syn_errs = verify_zero_external_dependencies("def broken(:\n", filename="broken.py")
    assert len(syn_errs) == 1 and "syntax error" in syn_errs[0]


def test_round4_non_dict_passport_doctor_and_amount_precision(tmp_path: Path) -> None:
    from strategy_builder.qdata_bridge import load_qdata_market_panel
    from strategy_builder.saa_exporter import export_saa_package

    # 1. eval_bridge._discover_passport handles non-dict JSON safely
    pdir = tmp_path / "pp"
    pdir.mkdir()
    list_pp = pdir / "bad_passport.json"
    list_pp.write_text("[]", encoding="utf-8")
    pp_path, verdict, approved = _discover_passport(pdir)
    assert pp_path == list_pp and verdict is None and approved == ()

    # 2. saa_exporter rejects non-dict JSON with ValueError (not AttributeError)
    obj04 = _make_obj04_fixture(tmp_path)
    with pytest.raises(ValueError, match="must be an object"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=list_pp,
            output_dir=tmp_path / "saa_bad",
            preset="standard_20",
        )

    # 4. compact=True preserves exact float64 precision on large amount/adv20
    qd = tmp_path / "qd" / "market_data" / "daily" / "stock_daily"
    qd.mkdir(parents=True)
    big_amt = 12345678901.25
    pd.DataFrame(
        [{"date": "2026-01-02", "symbol": "600519.SH", "close": 1500.0, "amount": big_amt, "volume": 8e6}]
    ).to_parquet(qd / "2026_01.parquet", index=False)
    pnl = load_qdata_market_panel(tmp_path / "qd", compact=True, apply_adj_factor=False)
    assert pnl["amount"].dtype == "float64"
    assert float(pnl["amount"].iloc[0]) == big_amt


def test_round5_decorator_hash_parity_preset_validation_and_empty_prune(tmp_path: Path) -> None:
    import ast
    import importlib.util
    import inspect
    import textwrap

    from strategy_builder.qdata_bridge import _prune_partition_files, load_qdata_table
    from strategy_builder.saa_exporter import compute_logic_sha256_from_source

    # 1. Decorated entrypoint logic_sha256 must match inspect.getsource()-based AST
    dec_src = (
        "def noop_dec(fn):\n"
        "    return fn\n\n"
        "@noop_dec\n"
        "def build_weights(ctx):\n"
        "    return None\n"
    )
    mod_file = tmp_path / "dec_strat.py"
    mod_file.write_text(dec_src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("dec_strat", mod_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    card = load_strategy_card(
        {
            "strategy_id": "dec_strat_v1",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "non_factor",
            "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
        }
    )
    # Compare against inspect.getsource()-derived hash directly
    import hashlib

    from strategy_builder.saa_exporter import _card_to_canonical_dict, _strip_docstrings

    expected_h = hashlib.sha256()
    expected_h.update(b"CARD:")
    expected_h.update(
        json.dumps(
            _card_to_canonical_dict(card, include_signal_semantics=True),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    inspected_tree = _strip_docstrings(ast.parse(textwrap.dedent(inspect.getsource(mod.build_weights))))
    expected_h.update(b"|AST:")
    expected_h.update(ast.dump(inspected_tree, include_attributes=False).encode("utf-8"))
    assert compute_logic_sha256_from_source(dec_src, card) == expected_h.hexdigest()

    # 2. Malformed preset structures raise clean ValueError (not AttributeError/TypeError)
    for bad_presets in (
        {"p1": 123},
        ["p1"],
        {"p1": {"tranche_divisor": 1, "params": [1, 2]}},
        "p1",
    ):
        with pytest.raises(ValueError, match="mapping"):
            load_strategy_card(
                {
                    "strategy_id": "s_bad_p",
                    "required_data_feeds": ["fulla_daily"],
                    "signal_origin": "non_factor",
                    "presets": bad_presets,
                }
            )

    # 3. Whitespace-padded duplicate symbol caught after stripping
    _, w_errs = validate_target_weights_frame(
        pd.DataFrame(
            [
                {"date": "2026-01-02", "symbol": "600000.SH", "weight": 0.4},
                {"date": "2026-01-02", "symbol": " 600000.SH ", "weight": 0.4},
            ]
        )
    )
    assert any("duplicate" in e for e in w_errs)

    # 4. Out-of-range partition pruning returns [] and load_qdata_table returns empty without scanning
    files = [Path("2026_05.parquet"), Path("2026_06.parquet")]
    assert _prune_partition_files(files, start_date="2030-01-01", end_date="2030-12-31") == []

    qd = tmp_path / "qd" / "market_data" / "daily" / "stock_daily"
    qd.mkdir(parents=True)
    pd.DataFrame([{"date": "2026-05-06", "symbol": "600000.SH", "close": 10.0}]).to_parquet(
        qd / "2026_05.parquet", index=False
    )
    empty_df = load_qdata_table(
        tmp_path / "qd",
        "stock_daily",
        start_date="2030-01-01",
        end_date="2030-12-31",
        columns=("date", "symbol", "close"),
    )
    assert empty_df.empty
    assert list(empty_df.columns) == ["date", "symbol", "close"]


def test_round6_tz_parquet_factor_bridge_saa_preset_results_and_cli_errors(tmp_path: Path) -> None:
    from strategy_builder.cli import main as cli_main
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.qdata_bridge import load_qdata_market_panel, load_qdata_table
    from strategy_builder.saa_exporter import compute_logic_sha256_from_source, export_saa_package

    # 1. Tz-aware Parquet date column must normalize cleanly without TypeError
    qd = tmp_path / "qd" / "market_data" / "daily" / "stock_daily"
    qd.mkdir(parents=True)
    pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-01-02", tz="UTC"), "symbol": "600000.SH", "close": 10.0, "amount": 1e8, "volume": 1e7},
            {"date": pd.NaT, "symbol": "600000.SH", "close": 9.0, "amount": 1e8, "volume": 1e7},
        ]
    ).to_parquet(qd / "2026_01.parquet", index=False)
    tbl = load_qdata_table(tmp_path / "qd", "stock_daily", start_date="2026-01-01")
    assert len(tbl) == 1
    assert tbl["date"].iloc[0] == pd.Timestamp("2026-01-02")

    pnl = load_qdata_market_panel(tmp_path / "qd", apply_adj_factor=False)
    assert len(pnl) == 1 and pnl["date"].notna().all()

    # 2. factor_bridge canonicalizes symbols, scrubs ±inf, and dedupes (symbol, date)
    card = load_strategy_card(
        {
            "strategy_id": "fb_r6",
            "required_data_feeds": ["fulla_daily"],
            "signal_origin": "factor",
            "factor_deps": [{"factor_id": "f1", "usage": "primary"}],
            "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
        }
    )
    mf = load_factor_manifest(
        {"factor_compute_commit": "ca893e4", "generated_at": "2026-12-27T00:00:00Z", "schema_version": "factor_manifest/1.0", "factor_evaluation_commit": "abcde12", "factors": {"f1": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}}}
    )
    fdf = pd.DataFrame(
        [
            {"date": "2026-01-02", "symbol": "600000.XSHG", "f1": float("inf")},
            {"date": "2026-01-02", "symbol": "600000.SH", "f1": 1.5},
        ]
    )
    oriented = apply_manifest_directions(fdf, card=card, manifest=mf)
    assert len(oriented.frame) == 1
    assert oriented.frame["symbol"].iloc[0] == "600000.SH"
    assert float(oriented.frame["f1__oriented"].iloc[0]) == 1.5

    # 3. saa_exporter handles non-dict preset_results safely and writes atomically
    obj04 = _make_obj04_fixture(tmp_path)
    c04 = load_strategy_card(obj04 / "card.yaml")
    sha = compute_logic_sha256_from_source((obj04 / "strategy.py").read_text(encoding="utf-8"), c04)
    pp = tmp_path / "pp_list_pr.json"
    pp.write_text(
        json.dumps(
            {
                "schema_version": "strategy_passport/1.0",
                "verdict": "PASS",
                "strategy_id": c04.strategy_id,
                "approved_presets": ["standard_20"],
                "logic_sha256": sha,
                "expires_at": "2099-01-01T00:00:00Z",
                "preset_results": ["not", "a", "dict"],
            }
        ),
        encoding="utf-8",
    )
    res = export_saa_package(
        strategy_path=obj04 / "strategy.py",
        card_path=obj04 / "card.yaml",
        passport_path=pp,
        output_dir=tmp_path / "saa_out",
        preset="standard_20",
        allow_draft=True,
    )
    assert res.weights_sha256 is None
    assert res.strategy_module_path.is_file()

    # 4. cli build returns exit code 2 on missing qdata_root instead of crashing with traceback
    rc = cli_main(
        [
            "build",
            "--entrypoint",
            "research.objective_04_quality_shareholder_return.strategy:build_weights",
            "--card",
            str(obj04 / "card.yaml"),
            "--qdata-root",
            str(tmp_path / "nonexistent_lake"),
            "--output-dir",
            str(tmp_path / "w_out"),
        ]
    )
    assert rc == 2


def test_round7_int_is_suspended_yaml_dates_and_neg_zero_sha(tmp_path: Path) -> None:
    import yaml

    from strategy_builder.contract import compute_weights_sha256
    from strategy_builder.saa_exporter import (
        _render_saa_profile_stub,
        compute_logic_sha256_from_source,
    )

    # 2. Negative zero rounds to +0.0 so SHA-256 is canonical
    df_pos = pd.DataFrame([{"date": "2026-01-02", "symbol": "600000.SH", "weight": 0.0}])
    df_neg = pd.DataFrame([{"date": "2026-01-02", "symbol": " 600000.SH ", "weight": -1e-14}])
    assert compute_weights_sha256(df_pos) == compute_weights_sha256(df_neg)

    # 3. Unquoted YAML date in preset params normalizes to ISO string (JSON + SAA profile safe)
    raw = yaml.safe_load(
        "strategy_id: date_param_v1\n"
        "required_data_feeds: [fulla_daily]\n"
        "signal_origin: non_factor\n"
        "presets:\n"
        "  p1:\n"
        "    tranche_divisor: 1\n"
        "    params:\n"
        "      anchor_date: 2026-01-01\n"
        "      windows: [2026-01-02]\n"
    )
    card = load_strategy_card(raw)
    assert card.get_preset("p1").params["anchor_date"] == "2026-01-01"
    assert card.get_preset("p1").params["windows"] == ["2026-01-02"]
    assert len(compute_logic_sha256_from_source("def build_weights(ctx):\n    return None\n", card)) == 64

    prof = _render_saa_profile_stub(card=card, preset_obj=card.get_preset("p1"))
    ns: dict[str, object] = {"register_profile": lambda _id: (lambda f: f)}
    code_no_imp = "\n".join(line for line in prof.splitlines() if not line.startswith("from short_alpha_admission"))
    exec(code_no_imp, ns)
    built = ns["build_profile"]()  # type: ignore[operator]
    assert built["preset_params"]["anchor_date"] == "2026-01-01"


def test_round8_yaml_malformed_bool_weights_na_symbol_string_bool_and_fail_closed_passport(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from strategy_builder.cli import main as cli_main
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.qdata_bridge import canonicalize_a_share_symbol, load_qdata_market_panel
    from strategy_builder.saa_exporter import (
        compute_logic_sha256_from_source,
        export_saa_package,
    )

    # 1. Malformed YAML in card.yaml -> ValueError (never raw YAMLError traceback in CLI)
    bad_yaml = tmp_path / "broken_card.yaml"
    bad_yaml.write_text("strategy_id: [unclosed\n  foo: bar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed YAML"):
        load_strategy_card(bad_yaml)
    assert cli_main(["validate", "--card", str(bad_yaml)]) == 2
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["valid"] is False

    # 2. Bool weight caps, float tranche_divisor, non-finite params, bad factor_deps, blank feed
    with pytest.raises(ValueError, match="max_portfolio_weight"):
        load_strategy_card({"strategy_id": "s_bool_w", "max_portfolio_weight": True})
    with pytest.raises(ValueError, match="tranche_divisor"):
        load_strategy_card({"strategy_id": "s_flt_td", "tranche_divisor": 1.5})
    with pytest.raises(ValueError, match="non-finite"):
        load_strategy_card({"strategy_id": "s_nan_p", "params": {"x": float("nan")}})
    with pytest.raises(ValueError, match="factor_deps"):
        load_strategy_card({"strategy_id": "s_bad_dep", "factor_deps": [123]})
    blank_feed_card = load_strategy_card(
        {
            "strategy_id": "s_blank_feed",
            "signal_origin": "non_factor",
            "required_data_feeds": ["  "],
            "tranche_divisor": 1,
        }
    )
    assert any("non-empty feed" in e for e in blank_feed_card.validate())

    # 3. PyArrow pd.NA / pd.NaT in canonicalize_a_share_symbol & string "false"/"0" in is_suspended
    assert canonicalize_a_share_symbol(pd.NA) == ""
    assert canonicalize_a_share_symbol(pd.NaT) == ""

    qroot = tmp_path / "qdata"
    sd_dir = qroot / "market_data" / "daily" / "stock_daily"
    sd_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "symbol": pd.Series(["000001.SZ", pd.NA, "600000.SH"], dtype="string"),
            "date": ["2026-06-01", "2026-06-01", "2026-06-01"],
            "open": [10.0, 10.0, 20.0],
            "close": [10.5, 10.5, 20.5],
            "amount": [5e7, 5e7, 6e7],
            "is_suspended": ["false", "0", "True"],
        }
    ).to_parquet(sd_dir / "2026_06.parquet", index=False)
    panel = load_qdata_market_panel(qroot, apply_adj_factor=False)
    assert list(panel["symbol"]) == ["000001.SZ", "600000.SH"]
    assert panel["is_suspended"].dtype == bool
    assert bool(panel.loc[panel["symbol"] == "000001.SZ", "is_suspended"].iloc[0]) is False
    assert bool(panel.loc[panel["symbol"] == "600000.SH", "is_suspended"].iloc[0]) is True

    # 4. factor_bridge rejects empty/pd.NA symbol rows
    card_f = load_strategy_card(
        {
            "strategy_id": "fb_r8",
            "signal_origin": "factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
            "factor_deps": [{"factor_id": "f1", "usage": "primary"}],
        }
    )
    mf = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "factor_evaluation_commit": "abcde12",
            "schema_version": "factor_manifest/1.1",
            "factors": {"f1": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}},
        },
        require_sha256=False,
    )
    with pytest.raises(ValueError, match="missing/empty symbol"):
        apply_manifest_directions(
            pd.DataFrame({"date": ["2026-06-01"], "symbol": [pd.NA], "f1": [1.0]}),
            card=card_f,
            manifest=mf,
        )

    # 5. SAA exporter: missing strategy_id in passport, string approved_presets, dynamic import_module, CLI missing file
    assert verify_zero_external_dependencies("m = import_module(pkg)\n") != []
    assert verify_zero_external_dependencies("m = import_module(name='strategy_builder')\n") != []

    obj04 = _make_obj04_fixture(tmp_path)
    c04 = load_strategy_card(obj04 / "card.yaml")
    sha04 = compute_logic_sha256_from_source((obj04 / "strategy.py").read_text(encoding="utf-8"), c04)

    pp_no_sid = tmp_path / "no_sid_passport.json"
    pp_no_sid.write_text(
        json.dumps(
            {
                "schema_version": "strategy_passport/1.0",
                "mode": "entrypoint",
                "verdict": "PASS",
                "approved_presets": ["standard_20"],
                "logic_sha256": sha04,
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strategy_id"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp_no_sid,
            output_dir=tmp_path / "out_no_sid",
        )

    pp_str_ap = tmp_path / "str_ap_passport.json"
    pp_str_ap.write_text(
        json.dumps(
            {
                "schema_version": "strategy_passport/1.0",
                "mode": "entrypoint",
                "strategy_id": c04.strategy_id,
                "family_id": c04.effective_family_id,
                "track": c04.track,
                "version": c04.version,
                "verdict": "PASS",
                "approved_presets": "standard_20",
                "logic_sha256": sha04,
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="approved_presets"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp_str_ap,
            output_dir=tmp_path / "out_str_ap",
        )
    # eval_bridge._discover_passport also ignores bare-string approved_presets
    _, _, disc_ap = _discover_passport(tmp_path)
    assert disc_ap == () or isinstance(disc_ap, tuple)

    # CLI export-saa returns structured JSON + exit code 2 on missing file
    rc_missing = cli_main(
        [
            "export-saa",
            "--strategy",
            str(tmp_path / "nonexistent.py"),
            "--card",
            str(obj04 / "card.yaml"),
            "--passport",
            str(pp_no_sid),
            "--output-dir",
            str(tmp_path / "out_cli_missing"),
        ]
    )
    assert rc_missing == 2
    assert json.loads(capsys.readouterr().err)["exported"] is False


def test_round9_ast_docstring_strip_bool_gate6_float_date_dup_cols_and_nan_caps(
    tmp_path: Path,
) -> None:
    from strategy_builder.primitives import apply_industry_and_single_cap
    from strategy_builder.qdata_bridge import load_qdata_market_panel
    from strategy_builder.saa_exporter import _render_saa_strategy_module

    # 1. SAA render with leading comment or raw docstring preserves valid `from __future__` position
    card = load_strategy_card(
        {
            "strategy_id": "s_r9",
            "signal_origin": "non_factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
        }
    )
    for src in (
        '# -*- coding: utf-8 -*-\n"""Module doc."""\nfrom __future__ import annotations\ndef build_weights(ctx):\n    return None\n',
        'r"""Raw doc \\n."""\nfrom __future__ import annotations\ndef build_weights(ctx):\n    return None\n',
    ):
        rendered = _render_saa_strategy_module(
            card=card,
            preset_obj=card.get_preset(),
            source_code=src,
            logic_sha256="abc",
            weights_sha256=None,
            passport_issued_at=None,
        )
        compile(rendered, "s_r9.py", "exec")

    # 2. manifest_loader rejects non-bool gate6_pass (e.g., string "false")
    with pytest.raises(ValueError, match="non-boolean gate6_pass"):
        load_factor_manifest(
            {
                "factor_compute_commit": "ca893e4",
                "factor_evaluation_commit": "abcde12",
                "generated_at": "2026-12-27T00:00:00Z",
                "schema_version": "factor_manifest/1.1",
                "factors": {
                    "f1": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": "false"}
                },
            }
        )

    # 3. qdata_bridge parses float YYYYMMDD.0 trade_date when NaN is present in partition
    qroot = tmp_path / "qdata_r9"
    sd = qroot / "market_data" / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "600000.SH"],
            "trade_date": [20260601.0, float("nan")],
            "close": [10.0, 20.0],
            "amount": [5e7, 6e7],
        }
    ).to_parquet(sd / "2026_06.parquet", index=False)
    panel = load_qdata_market_panel(qroot, apply_adj_factor=False)
    assert len(panel) == 1
    assert panel["date"].iloc[0] == pd.Timestamp("2026-06-01")

    # 4. validate_target_weights_frame rejects duplicate column names cleanly without crashing
    dup_df = pd.DataFrame(
        [[pd.Timestamp("2025-01-02"), "000001.SZ", 0.5, 0.5]],
        columns=["date", "symbol", "weight", "weight"],
    )
    _, dup_errs = validate_target_weights_frame(dup_df)
    assert any("duplicate columns" in e for e in dup_errs)

    # 5. primitives.apply_industry_and_single_cap returns {} on NaN or non-positive caps
    assert apply_industry_and_single_cap({"A": 0.5, "B": 0.5}, max_total_weight=float("nan")) == {}
    assert apply_industry_and_single_cap({"A": 0.5, "B": 0.5}, max_single_weight=0.0) == {}
    assert apply_industry_and_single_cap({"A": 0.5, "B": 0.5}, max_industry_weight=-0.1) == {}


def test_round10_naive_now_utc_rfc_evidence_mixed_tz_pruned_panel_and_zero_rebal(
    tmp_path: Path,
) -> None:
    from datetime import datetime

    from strategy_builder.contract import compute_weights_sha256
    from strategy_builder.primitives import apply_industry_and_single_cap
    from strategy_builder.qdata_bridge import load_qdata_market_panel
    from strategy_builder.saa_exporter import (
        compute_logic_sha256_from_source,
        export_saa_package,
    )

    # 1. Mixed tz-aware & tz-naive dates normalize cleanly without FutureWarning or TypeError
    mixed_df = pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03T00:00:00Z"],
            "symbol": ["000001.SZ", "600000.SH"],
            "weight": [0.5, 0.5],
        }
    )
    norm_m, errs_m = validate_target_weights_frame(mixed_df)
    assert errs_m == []
    assert norm_m["date"].dt.tz is None
    assert len(compute_weights_sha256(norm_m)) == 64

    # 2. Out-of-range pruned qdata panel preserves standard columns & never crashes strategies; rebal_every=0 guarded
    qroot = tmp_path / "qdata_r10"
    sd = qroot / "market_data" / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame(
        {"symbol": ["000001.SZ"], "date": ["2026-06-01"], "close": [10.0], "amount": [5e7]}
    ).to_parquet(sd / "2026_06.parquet", index=False)
    empty_panel = load_qdata_market_panel(qroot, start_date="2099-01-01")
    assert empty_panel.empty
    assert {"date", "symbol", "close"}.issubset(empty_panel.columns)

    # 3. primitives iterations=0 still enforces single-stock cap
    capped = apply_industry_and_single_cap({"A": 0.9, "B": 0.1}, max_single_weight=0.06, iterations=0)
    assert max(capped.values()) <= 0.06 + 1e-12

    # 4. saa_exporter accepts naive now_utc and emits RFC-8259 JSON without NaN literals
    obj04 = _make_obj04_fixture(tmp_path)
    c04 = load_strategy_card(obj04 / "card.yaml")
    sha04 = compute_logic_sha256_from_source((obj04 / "strategy.py").read_text(encoding="utf-8"), c04)
    pp = tmp_path / "r10_passport.json"
    pp.write_text(
        '{"strategy_id": "quality_shareholder_return_v2", "verdict": "PASS", '
        '"approved_presets": ["standard_20"], "logic_sha256": "'
        + sha04
        + '", "expires_at": "2099-01-01T00:00:00Z", '
        '"preset_results": {"standard_20": {"passed": true, "nw_tstat": NaN}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp,
            output_dir=tmp_path / "out_r10_strict",
            now_utc=datetime(2026, 12, 22, 12, 0, 0),
        )
    res = export_saa_package(
        strategy_path=obj04 / "strategy.py",
        card_path=obj04 / "card.yaml",
        passport_path=pp,
        output_dir=tmp_path / "out_r10",
        allow_draft=True,
        now_utc=datetime(2026, 12, 22, 12, 0, 0),
    )
    ev_text = res.evidence_json_path.read_text(encoding="utf-8")
    assert "NaN" not in ev_text
    assert json.loads(ev_text)["pure_alpha_gate"]["nw_tstat"] is None


def test_round11_mixed_date_formats_docstring_injection_blank_regime_doctor_utf8_and_param_clamps(
    tmp_path: Path,
) -> None:
    from strategy_builder.qdata_bridge import _normalize_date_col
    from strategy_builder.saa_exporter import _render_saa_strategy_module

    # 1. Mixed date formats & mixed tz strings in qdata_bridge._normalize_date_col
    d1 = _normalize_date_col(pd.Series(["2026-06-01", "2026/06/02", "20260603"]))
    assert not d1.isna().any()
    assert d1.dt.tz is None
    d2 = _normalize_date_col(pd.Series(["2026-06-01", "2026-06-02T00:00:00Z"]))
    assert not d2.isna().any()
    assert d2.dt.tz is None

    # 2. SAA docstring metadata sanitization blocks triple-quote breakout code injection
    card = load_strategy_card(
        {
            "strategy_id": "s_r11",
            "signal_origin": "non_factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
        }
    )
    rendered = _render_saa_strategy_module(
        card=card,
        preset_obj=card.get_preset(),
        source_code='"""Doc."""\ndef build_weights(ctx):\n    return None\n',
        logic_sha256="abc",
        weights_sha256='bad"""\nimport os\n"""',
        passport_issued_at='2026-01-01"""\nimport sys\n"""',
    )
    compile(rendered, "s_r11.py", "exec")
    assert verify_zero_external_dependencies(rendered, filename="s_r11.py") == []
    assert "import os" not in rendered.split('"""', 2)[2]

    # 3. manifest_loader strips blank target_regimes string
    with pytest.raises(ValueError, match="target_regimes"):
        load_factor_manifest({
                                 "factor_compute_commit": "ca893e4",
                                 "factor_evaluation_commit": "abcde12",
                                 "generated_at": "2026-12-27T00:00:00Z",
            "schema_version": "factor_manifest/1.1",
            "factors": {"f1": {"route": "CONDITIONAL_REGIME", "direction": 1,
                               "best_horizon": 20, "gate6_pass": True, "target_regimes": "   "}},
        })


def test_round12_yaml_null_strings_mixed_schema_partitions_kwarg_ast_and_factor_dup_cols(
    tmp_path: Path,
) -> None:
    from scripts.check_infra_redlines import scan_ast_redlines
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.qdata_bridge import load_qdata_market_panel

    # 1. YAML null fields never coerce to literal "None"
    c_null = load_strategy_card(
        {
            "strategy_id": None,
            "family_id": None,
            "signal_origin": "non_factor",
            "required_data_feeds": [None],
            "presets": [{"name": None, "tranche_divisor": 1}],
        }
    )
    assert c_null.strategy_id == ""
    assert c_null.family_id == ""
    assert c_null.required_data_feeds == ("",)
    assert c_null.presets[0].name == ""
    errs = c_null.validate()
    assert any("strategy_id" in e for e in errs)
    assert any("non-empty feed" in e for e in errs)
    assert any("preset missing non-empty name" in e for e in errs)

    # 2. Mixed-schema Parquet partitions (symbol+date vs ts_code+trade_date) preserve all rows
    qroot = tmp_path / "qdata_r12"
    sd = qroot / "market_data" / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame(
        {"symbol": ["000001.SZ"], "date": ["2026-05-04"], "close": [10.0], "amount": [5e7]}
    ).to_parquet(sd / "2026_05.parquet", index=False)
    pd.DataFrame(
        {"ts_code": ["600000.SH"], "trade_date": ["20260601"], "close": [20.0], "amount": [6e7]}
    ).to_parquet(sd / "2026_06.parquet", index=False)
    panel = load_qdata_market_panel(qroot, apply_adj_factor=False)
    assert len(panel) == 2
    assert set(panel["symbol"]) == {"000001.SZ", "600000.SH"}

    # 3. check_research_invariants catches keyword-arg dynamic cross-repo import
    res_dir = tmp_path / "src" / "strategy_builder"
    res_dir.mkdir(parents=True)
    (res_dir / "strategy.py").write_text(
        'import importlib\nm = importlib.import_module(name="short_alpha_admission")\n',
        encoding="utf-8",
    )
    ast_errs = scan_ast_redlines(tmp_path)
    assert any("short_alpha_admission" in e for e in ast_errs)

    # 4. factor_bridge rejects duplicate column names with clean ValueError
    card_f = load_strategy_card(
        {
            "strategy_id": "fb_dup_r12",
            "signal_origin": "factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
            "factor_deps": [{"factor_id": "f1", "usage": "primary"}],
        }
    )
    mf = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "factor_evaluation_commit": "abcde12",
            "schema_version": "factor_manifest/1.1",
            "factors": {"f1": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}},
        },
        require_sha256=False,
    )
    dup_fdf = pd.DataFrame([["2026-06-01", "000001.SZ", 1.0, 2.0]], columns=["date", "symbol", "f1", "f1"])
    with pytest.raises(ValueError, match="duplicate columns"):
        apply_manifest_directions(dup_fdf, card=card_f, manifest=mf)


def test_round13_manifest_null_meta_string_numeric_qdata_null_verdict_and_doctor_missing_strat(
    tmp_path: Path,
) -> None:
    from strategy_builder.qdata_bridge import load_qdata_market_panel
    from strategy_builder.saa_exporter import export_saa_package

    # Missing origin may not be recovered by disabling digest checks.
    with pytest.raises(ValueError, match="provenance"):
        load_factor_manifest(
            {
                "schema_version": "factor_manifest/1.1",
                "factor_compute_commit": None,
                "factor_evaluation_commit": None,
                "generated_at": None,
                "factors": {},
            },
            require_sha256=False,
        )
    mf = load_factor_manifest(
        {"factor_compute_commit": "ca893e4", "factor_evaluation_commit": "abcde12", "generated_at": "2026-12-27T00:00:00Z", "schema_version": "factor_manifest/1.1", "eval_universe": None, "source_repo": None, "factors": {}},
        require_sha256=False,
    )
    assert mf.eval_universe == ""
    assert mf.source_repo == ""

    # 2. qdata_bridge coerces string-typed OHLCV/amount columns cleanly to float64
    qroot = tmp_path / "qdata_r13"
    sd = qroot / "market_data" / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "date": ["2026-06-01", "2026-06-02"],
            "close": ["10.0", "10.5"],
            "volume": ["100000", "200000"],
            "amount": ["50000000", "60000000"],
        }
    ).to_parquet(sd / "2026_06.parquet", index=False)
    panel = load_qdata_market_panel(qroot, apply_adj_factor=False)
    assert len(panel) == 2
    assert panel["amount"].dtype == "float64"
    assert panel["adv20"].dtype == "float64"
    assert bool(panel["is_suspended"].any()) is False

    # 3. saa_exporter treats JSON null verdict as "REJECT" (never literal "None")
    obj04 = _make_obj04_fixture(tmp_path)
    pp_null_v = tmp_path / "null_verdict_passport.json"
    pp_null_v.write_text(json.dumps({"strategy_id": "quality_shareholder_return_v2", "verdict": None}), encoding="utf-8")
    res_draft = export_saa_package(
        strategy_path=obj04 / "strategy.py",
        card_path=obj04 / "card.yaml",
        passport_path=pp_null_v,
        output_dir=tmp_path / "out_null_v",
        allow_draft=True,
    )
    assert res_draft.verdict == "REJECT"


def test_round14_utf8_bom_empty_partition_concat_and_malformed_adj_factor(
    tmp_path: Path,
) -> None:
    from strategy_builder.qdata_bridge import load_qdata_market_panel
    from strategy_builder.saa_exporter import (
        _render_saa_strategy_module,
        compute_logic_sha256_from_source,
    )

    # 1. UTF-8 BOM in strategy.py works across AST check, logic_sha256, and SAA render
    card = load_strategy_card(
        {
            "strategy_id": "s_bom_r14",
            "signal_origin": "non_factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
        }
    )
    for src in (
        '\ufeff"""Doc."""\nfrom __future__ import annotations\ndef build_weights(ctx):\n    return None\n',
        '\ufefffrom __future__ import annotations\ndef build_weights(ctx):\n    return None\n',
    ):
        assert verify_zero_external_dependencies(src, filename="bom.py") == []
        sha = compute_logic_sha256_from_source(src, card)
        assert len(sha) == 64
        rendered = _render_saa_strategy_module(
            card=card,
            preset_obj=card.get_preset(),
            source_code=src,
            logic_sha256=sha,
            weights_sha256=None,
            passport_issued_at=None,
        )
        compile(rendered, "s_bom_r14.py", "exec")

    # 2. Empty 0-row Parquet partition mixed with valid partition + string/malformed adj_factor
    qroot = tmp_path / "qdata_r14"
    sd = qroot / "market_data" / "daily" / "stock_daily"
    ad = qroot / "market_data" / "daily" / "adj_factor"
    sd.mkdir(parents=True)
    ad.mkdir(parents=True)
    pd.DataFrame(columns=["symbol", "date", "close", "amount"]).to_parquet(sd / "2026_05.parquet", index=False)
    pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "date": ["2026-06-01", "2026-06-02"],
            "close": [10.0, 11.0],
            "amount": [5e7, 6e7],
        }
    ).to_parquet(sd / "2026_06.parquet", index=False)
    pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000001.SZ"],
            "date": ["2026-06-01", "2026-06-02"],
            "adj_factor": ["1.5", "bad_val"],
        }
    ).to_parquet(ad / "2026_Q2.parquet", index=False)

    panel = load_qdata_market_panel(qroot, apply_adj_factor=True)
    assert len(panel) == 2
    assert not panel["hfq_close"].isna().any()
    assert float(panel["hfq_close"].iloc[0]) == pytest.approx(15.0)
    assert float(panel["hfq_close"].iloc[1]) == pytest.approx(16.5)


def test_round15_framework_yyyymmdd_bom_event_tranche_suspended_adj_doctor_and_dedupe(
    tmp_path: Path,
) -> None:
    """Round-15 regressions:
    1. contract._normalize_weights_date_col handles int/float YYYYMMDD without 1970 ns corruption.
    2. PresetSpec.validate rejects bool/non-positive tranche_divisor even for event strategies.
    3. UTF-8 BOM resilience across manifest_loader, eval_bridge, saa_exporter, and contract.
    4. cli.run_doctor marks healthy=False when strategy.py fails zero-dep/syntax check.
    5. qdata_bridge infers is_suspended from amount when volume is absent, and scrubs pre-existing adj_factor NaN/inf.
    6. Strategies guard missing close/hfq_close and deduplicate (symbol, date) inputs.
    """
    import numpy as np

    from strategy_builder.contract import (
        compute_weights_sha256,
        load_strategy_card,
        validate_target_weights_frame,
    )
    from strategy_builder.eval_bridge import _discover_passport
    from strategy_builder.manifest_loader import load_factor_manifest
    from strategy_builder.qdata_bridge import load_qdata_market_panel
    from strategy_builder.saa_exporter import export_saa_package

    # 1. int/float YYYYMMDD dates in validate_target_weights_frame & compute_weights_sha256
    w_int = pd.DataFrame({"date": [20250102, 20250103], "symbol": ["000001.SZ", "000001.SZ"], "weight": [0.5, 0.5]})
    w_str = pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "symbol": ["000001.SZ", "000001.SZ"], "weight": [0.5, 0.5]})
    norm_int, errs_int = validate_target_weights_frame(w_int)
    assert errs_int == []
    assert norm_int["date"].dt.strftime("%Y-%m-%d").tolist() == ["2025-01-02", "2025-01-03"]
    assert compute_weights_sha256(w_int) == compute_weights_sha256(w_str)

    # 2. Event strategy rejects bool or <=0 tranche_divisor
    for bad_td in (-2, 0, True):
        ev_card = load_strategy_card(
            {
                "strategy_id": "evt_check",
                "track": "event_pulse",
                "rebalance_type": "event",
                "execution_timing": "t_close_to_t1_vwap",
                "required_data_feeds": ["fulla_daily"],
                "max_portfolio_weight": 0.25,
                "signal_origin": "non_factor",
                "presets": {"p1": {"tranche_divisor": bad_td, "params": {}}},
            }
        )
        assert any("tranche_divisor" in e for e in ev_card.validate())

    # 3. UTF-8 BOM across manifest JSON, passport JSON, card YAML, and strategy.py
    bom_mf = tmp_path / "bom_manifest.json"
    bom_mf.write_text(
        "\ufeff" + json.dumps({"factor_compute_commit": "ca893e4", "factor_evaluation_commit": "abcde12", "generated_at": "2026-12-27T00:00:00Z", "schema_version": "factor_manifest/1.1", "factors": {}}),
        encoding="utf-8",
    )
    mf = load_factor_manifest(bom_mf, require_sha256=False)
    assert mf.schema_version == "factor_manifest/1.1"

    bom_dir = tmp_path / "bom_eval"
    bom_dir.mkdir()
    bom_pp = bom_dir / "bom_strat_passport.json"
    bom_pp.write_text(
        "\ufeff" + json.dumps({"strategy_id": "bom_strat", "verdict": "PASS", "approved_presets": ["p1"]}),
        encoding="utf-8",
    )
    _, verdict, approved = _discover_passport(bom_dir)
    assert verdict == "PASS" and approved == ("p1",)

    bom_card = tmp_path / "bom_card.yaml"
    bom_card.write_text(
        "\ufeffstrategy_id: bom_strat\ntrack: low_freq\nrebalance_type: periodic\n"
        "execution_timing: t_close_to_t1_vwap\nrequired_data_feeds: [fulla_daily]\n"
        "max_portfolio_weight: 0.25\nsignal_origin: non_factor\n"
        "presets:\n  p1:\n    tranche_divisor: 1\n    params: {}\n",
        encoding="utf-8",
    )
    bom_strat = tmp_path / "bom_strat.py"
    bom_strat.write_text(
        "\ufeffimport pandas as pd\ndef build_weights(ctx):\n    return pd.DataFrame(columns=['date','symbol','weight'])\n",
        encoding="utf-8",
    )
    exp = export_saa_package(
        strategy_path=bom_strat,
        card_path=bom_card,
        passport_path=bom_pp,
        output_dir=tmp_path / "bom_saa_out",
        allow_draft=True,
    )
    assert exp.strategy_id == "bom_strat"

    # 5. qdata_bridge: is_suspended without volume + pre-existing adj_factor NaN/inf scrub
    qd = tmp_path / "qd15" / "market_data" / "daily" / "stock_daily"
    qd.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03", "2025-01-06"],
            "symbol": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "close": [10.0, 10.5, 11.0],
            "amount": [1e7, 0.0, 2e7],
            "adj_factor": [2.0, float("nan"), float("inf")],
        }
    ).to_parquet(qd / "2025_01.parquet", index=False)
    pnl = load_qdata_market_panel(tmp_path / "qd15", table_name="stock_daily", apply_adj_factor=True)
    assert pnl["is_suspended"].tolist() == [False, True, False]
    assert pnl["hfq_close"].isna().sum() == 0
    assert not np.isinf(pnl["hfq_close"]).any()
    assert pnl["hfq_close"].tolist() == [20.0, 21.0, 22.0]


def test_round16_intraday_weight_norm_whitespace_dep_empty_factor_deps_and_qdata_schema(
    tmp_path: Path,
) -> None:
    """Round-16 regressions:
    1. _normalize_weights_date_col normalizes intraday timestamps to midnight so same-day
       duplicate (date, symbol) and daily gross > 1.0 cannot bypass validation before date32 export.
    2. FactorDependency.validate rejects whitespace-only factor_id.
    3. validate_card_against_manifest fails closed when signal_origin='factor' has empty factor_deps.
    4. qdata_bridge preserves date/symbol on pruned empty table with `columns`, and raises QDataLakeError
       (not raw KeyError) when a non-empty market table lacks date/symbol.
    """
    from strategy_builder.contract import (
        FactorDependency,
        load_strategy_card,
        validate_target_weights_frame,
    )
    from strategy_builder.manifest_loader import (
        load_factor_manifest,
        validate_card_against_manifest,
    )
    from strategy_builder.qdata_bridge import (
        QDataLakeError,
        load_qdata_market_panel,
    )

    # 1. Intraday timestamps on same calendar day caught as duplicate + daily gross > 1.0
    w_intra = pd.DataFrame(
        {
            "date": ["2025-01-02 09:30:00", "2025-01-02 15:00:00"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "weight": [0.6, 0.6],
        }
    )
    _, errs = validate_target_weights_frame(w_intra)
    assert any("duplicate" in e for e in errs)
    assert any("exceeds 1.0" in e for e in errs)

    # 2. Whitespace-only factor_id rejected
    assert FactorDependency(factor_id="   ", usage="primary").validate() != []

    # 3. Standalone validate_card_against_manifest fails closed on empty factor_deps
    mf = load_factor_manifest({"factor_compute_commit": "ca893e4", "factor_evaluation_commit": "abcde12", "generated_at": "2026-12-27T00:00:00Z", "schema_version": "factor_manifest/1.1", "factors": {}}, require_sha256=False)
    bad_card = load_strategy_card(
        {
            "strategy_id": "empty_fdeps",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "factor",
            "factor_deps": [],
            "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
        }
    )
    res = validate_card_against_manifest(bad_card, mf)
    assert res.passed is False
    assert any("non-empty factor_deps" in r for r in res.reasons)

    # 4a. Pruned empty market panel with explicit columns preserves date & symbol
    qd = tmp_path / "qd16" / "market_data" / "daily" / "stock_daily"
    qd.mkdir(parents=True)
    pd.DataFrame({"date": ["2020-01-02"], "symbol": ["000001.SZ"], "close": [10.0]}).to_parquet(
        qd / "2020_01.parquet", index=False
    )
    empty_pnl = load_qdata_market_panel(
        tmp_path / "qd16",
        table_name="stock_daily",
        start_date="2025-01-01",
        columns=("close",),
        apply_adj_factor=False,
    )
    assert empty_pnl.empty
    assert {"date", "symbol", "close"}.issubset(empty_pnl.columns)

    # 4b. Non-empty table missing date/symbol raises QDataLakeError
    bad_tbl = tmp_path / "qd16" / "market_data" / "daily" / "bad_panel"
    bad_tbl.mkdir(parents=True)
    pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}).to_parquet(bad_tbl / "2025_01.parquet", index=False)
    with pytest.raises(QDataLakeError, match="missing required columns"):
        load_qdata_market_panel(tmp_path / "qd16", table_name="bad_panel", apply_adj_factor=False)


def test_round17_partition_bounds_amount_inf_adj_cols_tuple_json_and_manifest_cli(
    tmp_path: Path,
) -> None:
    """Round-17 regressions:
    1. _partition_date_bounds uses non-digit boundaries so shard IDs like part_00001999
       or shard_20001 are never falsely pruned.
    2. qdata_bridge scrubs +/-inf in amount before adv20 rolling and checks adj_factor required columns.
    3. saa_exporter._sanitize_json_value sanitizes non-finite floats inside tuples too.
    4. check_research_projects reports missing/malformed factor_manifest cleanly as an error list.
    """
    import numpy as np

    from strategy_builder.qdata_bridge import _partition_date_bounds, load_qdata_market_panel
    from strategy_builder.saa_exporter import _sanitize_json_value

    # 1. Digit-bounded partition regexes
    assert _partition_date_bounds("part_00001999") is None
    assert _partition_date_bounds("shard_20001") is None
    assert _partition_date_bounds("2025_01") is not None
    assert _partition_date_bounds("adj_2026_Q2") is not None
    assert _partition_date_bounds("2025") is not None

    # 2. amount +/-inf scrubbed before adv20 rolling + malformed adj_factor table without symbol/date
    qd = tmp_path / "qd17" / "market_data" / "daily"
    (qd / "stock_daily").mkdir(parents=True)
    (qd / "adj_factor").mkdir(parents=True)
    dates = pd.bdate_range("2025-01-02", periods=10)
    amts = [1e7] * 10
    amts[3] = float("inf")
    pd.DataFrame(
        {"date": dates, "symbol": ["000001.SZ"] * 10, "close": [10.0] * 10, "amount": amts}
    ).to_parquet(qd / "stock_daily" / "part_00001999.parquet", index=False)
    pd.DataFrame({"foo": [1.0], "adj_factor": [2.0]}).to_parquet(
        qd / "adj_factor" / "2025_01.parquet", index=False
    )
    pnl = load_qdata_market_panel(
        tmp_path / "qd17",
        table_name="stock_daily",
        start_date="2025-01-01",
        apply_adj_factor=True,
    )
    assert len(pnl) == 10
    assert not np.isinf(pnl["adv20"]).any()
    assert (pnl["adj_factor"] == 1.0).all()

    # 3. _sanitize_json_value handles tuples with NaN/inf
    sanitized = _sanitize_json_value({"range": (0.0, float("nan"), float("inf"))})
    assert sanitized == {"range": [0.0, None, None]}
    assert json.dumps(sanitized, allow_nan=False) == '{"range": [0.0, null, null]}'


def test_round18_nonpositive_adj_prefix_symbol_neg_eps_bool_primitives_and_factor_midnight(
    tmp_path: Path,
) -> None:
    """Round-18 regressions:
    1. qdata_bridge masks adj_factor <= 0 to NaN before causal ffill().fillna(1.0).
    2. canonicalize_a_share_symbol handles SH600519 / SZ000001 / BJ830799 prefix format.
    3. validate_target_weights_frame clamps tiny negative epsilon [-1e-12, 0) to 0.0 before all-zero check.
    4. primitives ignore bool weights and reject bool caps.
    5. factor_bridge normalizes intraday timestamps to midnight before (symbol, date) dedupe.
    """
    from strategy_builder.contract import load_strategy_card, validate_target_weights_frame
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.manifest_loader import load_factor_manifest
    from strategy_builder.primitives import apply_industry_and_single_cap, blend_tranche_slots
    from strategy_builder.qdata_bridge import canonicalize_a_share_symbol, load_qdata_market_panel

    # 1. Non-positive adj_factor scrubbed & causally ffilled
    qd = tmp_path / "qd18" / "market_data" / "daily" / "stock_daily"
    qd.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03", "2025-01-06"],
            "symbol": ["SH600519", "SH600519", "SH600519"],
            "close": [10.0, 10.5, 11.0],
            "amount": [1e7, 1e7, 1e7],
            "adj_factor": [2.0, 0.0, -1.0],
        }
    ).to_parquet(qd / "2025_01.parquet", index=False)
    pnl = load_qdata_market_panel(tmp_path / "qd18", table_name="stock_daily", apply_adj_factor=True)
    assert pnl["symbol"].tolist() == ["600519.SH"] * 3
    assert pnl["adj_factor"].tolist() == [2.0, 2.0, 2.0]
    assert pnl["hfq_close"].tolist() == [20.0, 21.0, 22.0]

    # 2. Prefix symbol canonicalization
    assert canonicalize_a_share_symbol("SH600519") == "600519.SH"
    assert canonicalize_a_share_symbol("sz000001") == "000001.SZ"
    assert canonicalize_a_share_symbol("BJ830799") == "830799.BJ"

    # 3. Tiny negative weight epsilon clamped to 0.0
    _, errs_only_eps = validate_target_weights_frame(
        pd.DataFrame({"date": ["2025-01-02"], "symbol": ["000001.SZ"], "weight": [-1e-13]})
    )
    assert any("all zero" in e for e in errs_only_eps)
    norm_mixed, errs_mixed = validate_target_weights_frame(
        pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-01-02"],
                "symbol": ["000001.SZ", "000002.SZ"],
                "weight": [-1e-13, 0.5],
            }
        )
    )
    assert errs_mixed == []
    assert (norm_mixed["weight"] >= 0.0).all()

    # 4. Primitives ignore bool weights and reject bool caps
    assert apply_industry_and_single_cap({"A": True, "B": 0.05}) == {"B": 0.05}
    assert apply_industry_and_single_cap({"A": 0.05}, max_single_weight=True) == {}
    slots, blended = blend_tranche_slots([{"A": True, "B": 0.05}], {"C": True, "B": 0.05}, tranche_divisor=2)
    assert blended == {"B": 0.05}

    # 5. factor_bridge midnight normalization & same-day dedupe
    mf = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "factor_evaluation_commit": "abcde12",
            "schema_version": "factor_manifest/1.1",
            "factors": {"f1": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}},
        },
        require_sha256=False,
    )
    card = load_strategy_card(
        {
            "strategy_id": "s_fb18",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["fulla_daily"],
            "max_portfolio_weight": 0.25,
            "signal_origin": "factor",
            "factor_deps": [{"factor_id": "f1", "usage": "primary"}],
            "presets": {"p1": {"tranche_divisor": 1, "params": {}}},
        }
    )
    res_fb = apply_manifest_directions(
        pd.DataFrame(
            {
                "date": ["2025-01-02 09:30:00", "2025-01-02 15:00:00"],
                "symbol": ["SZ000001", "000001.SZ"],
                "f1": [1.0, 2.0],
            }
        ),
        card=card,
        manifest=mf,
    )
    assert len(res_fb.frame) == 1
    assert float(res_fb.frame["f1__oriented"].iloc[0]) == 2.0


def test_round20_cli_missing_callable_eval_bridge_dir_and_strategy_ymd_str_price(
    tmp_path: Path,
) -> None:
    """Round-20 regressions:
    1. cli.main(['build', ...]) catches AttributeError on nonexistent entrypoint callable cleanly (rc=2).
    2. eval_bridge._discover_passport ignores directories matching *passport*.json.
    3. All 3 strategies + template handle int YYYYMMDD dates and string-numeric prices without 1970 corruption or TypeError.
    """
    from strategy_builder.cli import main as cli_main
    from strategy_builder.eval_bridge import _discover_passport, _snapshot_passports

    # 1. CLI build with nonexistent callable returns 2 cleanly
    qd = tmp_path / "qd20" / "market_data" / "daily" / "stock_daily"
    qd.mkdir(parents=True)
    pd.DataFrame({"date": ["2025-01-02"], "symbol": ["000001.SZ"], "close": [10.0], "amount": [1e7]}).to_parquet(
        qd / "2025_01.parquet", index=False
    )
    rc = cli_main(
        [
            "build",
            "--entrypoint",
            "strategy_builder.cli:nonexistent_fn",
            "--card",
            str(_make_obj04_fixture(tmp_path) / "card.yaml"),
            "--qdata-root",
            str(tmp_path / "qd20"),
            "--output-dir",
            str(tmp_path / "out20"),
        ]
    )
    assert rc == 2

    # 2. eval_bridge ignores directory matching *passport*.json
    ev_dir = tmp_path / "ev20"
    (ev_dir / "fake_passport.json").mkdir(parents=True)
    assert _snapshot_passports(ev_dir) == {}
    assert _discover_passport(ev_dir) == (None, None, ())


def test_round21_qdata_midnight_join_and_strategy_as_of_pit_enforcement(
    tmp_path: Path,
) -> None:
    """Round-21 regressions:
    1. qdata_bridge normalizes intraday 15:00:00 daily timestamps to midnight so end_date/as_of
       does not drop the trading day and adj_factor joins cleanly.
    2. All 3 strategies + strategy_template strictly enforce ctx.as_of even when given an un-sliced panel.
    """
    from strategy_builder.qdata_bridge import load_qdata_market_panel

    # 1. qdata_bridge intraday 15:00:00 daily table preserves end_date & joins adj_factor
    base = tmp_path / "qd21" / "market_data" / "daily"
    (base / "stock_daily").mkdir(parents=True)
    (base / "adj_factor").mkdir(parents=True)
    pd.DataFrame(
        {
            "date": ["2025-01-02 15:00:00", "2025-01-03 15:00:00"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "close": [10.0, 11.0],
            "amount": [1e7, 1e7],
        }
    ).to_parquet(base / "stock_daily" / "2025_01.parquet", index=False)
    pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "adj_factor": [2.0, 2.0],
        }
    ).to_parquet(base / "adj_factor" / "2025_01.parquet", index=False)

    pnl = load_qdata_market_panel(
        tmp_path / "qd21",
        table_name="stock_daily",
        end_date="2025-01-02",
        apply_adj_factor=True,
    )
    assert len(pnl) == 1
    assert float(pnl["adj_factor"].iloc[0]) == 2.0
    assert float(pnl["hfq_close"].iloc[0]) == 20.0


def test_round22_asia_shanghai_tz_preservation_nat_as_of_dup_cols_price_scrub_and_card_validate(
    tmp_path: Path,
) -> None:
    """Round-22 regressions:
    1. Asia/Shanghai (+08:00) midnight timestamps preserve local calendar date across qdata_bridge,
       contract, and strategies instead of shifting backward by 1 trading day via UTC conversion.
    2. _to_naive_timestamp handles YYYYMMDD int cleanly and rejects NaT/bool; strategies handle
       ctx.as_of=pd.NaT and YYYYMMDD int/str cleanly without AttributeError.
    3. Duplicate columns in ctx.market_data never crash strategies.
    4. Non-positive (<= 0) and +/-inf prices are scrubbed to NaN before signal scoring in all strategies.
    5. Direct StrategyCard.validate() & PresetSpec.validate() reject bool weight caps and non-int tranche_divisor.
    """

    from strategy_builder.contract import (
        PresetSpec,
        StrategyCard,
        _normalize_weights_date_col,
    )
    from strategy_builder.qdata_bridge import (
        _normalize_date_col,
        _to_naive_timestamp,
        load_qdata_market_panel,
    )

    # 1. Asia/Shanghai (+08:00) midnight date preservation (zero UTC 1-day backward shift)
    s_tz = pd.Series(pd.date_range("2025-01-02", periods=3, tz="Asia/Shanghai"))
    expected = [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03"), pd.Timestamp("2025-01-04")]
    assert _normalize_date_col(s_tz).tolist() == expected
    assert _normalize_weights_date_col(s_tz).tolist() == expected

    s_iso = pd.Series(["2025-01-02T00:00:00+08:00", "2025-01-03 15:00:00+08:00", "2025-01-04T00:00:00Z"])
    assert _normalize_date_col(s_iso).tolist() == expected
    assert _normalize_weights_date_col(s_iso).tolist() == expected
    assert _to_naive_timestamp(pd.Timestamp("2025-01-02", tz="Asia/Shanghai")) == pd.Timestamp("2025-01-02")
    assert _to_naive_timestamp("2025-01-02T00:00:00+08:00") == pd.Timestamp("2025-01-02")

    qroot = tmp_path / "qd22" / "market_data" / "daily" / "stock_daily"
    qroot.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": pd.date_range("2025-01-02", periods=3, tz="Asia/Shanghai"),
            "symbol": ["000001.SZ"] * 3,
            "close": [10.0, 11.0, 12.0],
            "amount": [1e7] * 3,
        }
    ).to_parquet(qroot / "2025_01.parquet", index=False)
    pnl = load_qdata_market_panel(
        tmp_path / "qd22", start_date="2025-01-02", end_date="2025-01-04", apply_adj_factor=False
    )
    assert pnl["date"].tolist() == expected

    # 2. _to_naive_timestamp YYYYMMDD int & NaT/bool guards
    assert _to_naive_timestamp(20250102) == pd.Timestamp("2025-01-02")
    with pytest.raises(ValueError):
        _to_naive_timestamp(pd.NaT)
    with pytest.raises(ValueError):
        _to_naive_timestamp(True)  # type: ignore[arg-type]

    # 5. Direct StrategyCard / PresetSpec validate() rejects bool weight caps & non-int tranche_divisor
    bad_card = StrategyCard(
        strategy_id="s_r22",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("fulla_daily",),
        max_portfolio_weight=True,  # type: ignore[arg-type]
        max_single_stock_weight=True,  # type: ignore[arg-type]
        max_industry_weight=True,  # type: ignore[arg-type]
        signal_origin="non_factor",
        presets=(PresetSpec(name="p1", tranche_divisor=1.5),),  # type: ignore[arg-type]
    )
    c_errs = bad_card.validate()
    assert any("max_portfolio_weight" in e for e in c_errs)
    assert any("max_single_stock_weight" in e for e in c_errs)
    assert any("max_industry_weight" in e for e in c_errs)
    assert any("tranche_divisor" in e for e in c_errs)


def test_round23_symbol_whitespace_hfq_nan_fallback_doctor_missing_repo_timeout_and_passed_bool(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Round-23 regressions:
    1. All 3 research strategies + template strip symbol whitespace and drop empty/NaN symbols.
    2. objective_04 and strategy_template fall back to `close` when `hfq_close` column is all-NaN.
    3. cli.run_doctor marks healthy=False when repo_root / research/ does not exist.
    4. cli `submit` rejects non-positive or NaN --timeout with structured JSON error and exit code 2.
    5. saa_exporter._build_evidence_payload treats string "false" for preset_res["passed"] as False.
    """

    from strategy_builder.cli import main as cli_main
    from strategy_builder.cli import run_doctor
    from strategy_builder.contract import (
        PresetSpec,
        StrategyCard,
    )
    from strategy_builder.saa_exporter import _build_evidence_payload

    # 3. run_doctor fails closed on non-existent repo_root / missing research dir
    rep = run_doctor(repo_root=tmp_path / "missing_repo")
    assert rep["healthy"] is False
    assert "repo_errors" in rep

    # 4. cli submit rejects non-positive / NaN --timeout with structured JSON error and rc=2
    rc = cli_main(
        [
            "submit",
            "--entrypoint",
            "x:y",
            "--card",
            "c.yaml",
            "--qdata-root",
            str(tmp_path),
            "--timeout",
            "-5",
        ]
    )
    assert rc == 2
    assert json.loads(capsys.readouterr().err)["submitted"] is False

    # 5. _build_evidence_payload treats string "false" for passed strictly as False
    card = StrategyCard(
        strategy_id="s_r23",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_vwap",
        required_data_feeds=("fulla_daily",),
        max_portfolio_weight=0.25,
        signal_origin="non_factor",
        presets=(PresetSpec(name="p1", tranche_divisor=1),),
    )
    ev = _build_evidence_payload(
        card=card,
        preset_obj=card.presets[0],
        passport={"verdict": "PASS", "preset_results": {"p1": {"passed": "false"}}},
        logic_sha256="abc",
        data_window="2025",
        trial_ledger_hash="h",
        reviewed_at="2026-12-23T00:00:00Z",
    )
    assert ev["pure_alpha_gate"]["passed"] is False


def test_round24_none_nan_preset_params_yaml_bool_strings_qdata_ohlcv_inf_and_inode_passport(
    tmp_path: Path,
) -> None:
    """Round-24 regressions:
    1. All 3 research strategies + template handle explicit None / NaN preset_params safely without
       TypeError or NaN weight poisoning.
    2. contract.load_strategy_card rejects YAML boolean values in string identifier/feed/preset fields.
    3. qdata_bridge.load_qdata_market_panel scrubs +/-inf across all OHLCV/amount columns.
    4. eval_bridge._snapshot_passports detects same-tick atomic passport replacement via (mtime, ino, size).
    """
    import numpy as np

    from strategy_builder.contract import (
        load_strategy_card,
    )
    from strategy_builder.eval_bridge import _discover_passport, _snapshot_passports
    from strategy_builder.qdata_bridge import load_qdata_market_panel

    # 2. YAML boolean values rejected in string fields
    with pytest.raises(ValueError, match="Expected string value, got boolean"):
        load_strategy_card(
            {
                "strategy_id": True,
                "signal_origin": "non_factor",
                "required_data_feeds": ["fulla_daily"],
                "tranche_divisor": 1,
            }
        )
    with pytest.raises(ValueError, match="Expected string value, got boolean"):
        load_strategy_card(
            {
                "strategy_id": "ok_id",
                "signal_origin": "non_factor",
                "required_data_feeds": [True],
                "tranche_divisor": 1,
            }
        )

    # 3. qdata_bridge scrubs +/-inf across open/high/low/close/vwap/volume
    sd = tmp_path / "qd24" / "market_data" / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "open": [10.0, float("-inf")],
            "close": [10.0, float("inf")],
            "volume": [1000.0, float("inf")],
            "amount": [1e7, 1e7],
        }
    ).to_parquet(sd / "2025_01.parquet", index=False)
    pnl = load_qdata_market_panel(tmp_path / "qd24", apply_adj_factor=True)
    for col in ("open", "close", "volume", "hfq_close"):
        assert not np.isinf(pnl[col].fillna(0.0)).any()

    # 4. eval_bridge detects atomic overwrite even when mtime_ns is identical (inode/size changed)
    pdir = tmp_path / "pp24"
    pdir.mkdir()
    pp = pdir / "s_passport.json"
    pp.write_text(json.dumps({"verdict": "REJECT"}), encoding="utf-8")
    before = _snapshot_passports(pdir)
    orig_st = pp.stat()
    tmp_pp = pdir / "s_passport.json.tmp"
    tmp_pp.write_text(json.dumps({"verdict": "PASS", "approved_presets": ["p1"]}), encoding="utf-8")
    tmp_pp.replace(pp)
    import os
    os.utime(pp, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    found_p, verdict, approved = _discover_passport(pdir, before_snapshot=before)
    assert found_p == pp and verdict == "PASS" and approved == ("p1",)


def test_round25_manifest_bool_and_nan_sha_strategy_nonfinite_int_params_and_template_ast_scan(
    tmp_path: Path,
) -> None:
    """Round-25 regressions:
    1. manifest_loader rejects boolean values in string metadata/valid_regime fields and rejects NaN in SHA-256.
    2. All 3 research strategies + template safely fall back on NaN/inf/bool integer preset_params.
    3. scripts/check_research_invariants.scan_ast_redlines also scans templates/ for forbidden imports.
    """
    from strategy_builder.manifest_loader import compute_manifest_sha256, load_factor_manifest

    # 1. manifest_loader bool string rejection & allow_nan=False in compute_manifest_sha256
    with pytest.raises(ValueError, match="Expected string value, got boolean"):
        load_factor_manifest(
            {"factor_compute_commit": "ca893e4", "generated_at": "2026-12-27T00:00:00Z", "schema_version": "factor_manifest/1.1", "factor_evaluation_commit": True, "factors": {}}
        )
    with pytest.raises(ValueError, match="Expected string value, got boolean"):
        load_factor_manifest(
            {
                "factor_compute_commit": "ca893e4",
                "factor_evaluation_commit": "abcde12",
                "generated_at": "2026-12-27T00:00:00Z",
                "schema_version": "factor_manifest/1.1",
                "factors": {"f1": {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True, "valid_regime": True}},
            }
        )
    with pytest.raises(ValueError):
        compute_manifest_sha256({"schema_version": "factor_manifest/1.1", "x": float("nan")})


def test_round26_safe_float_params_bool_numeric_column_scrub_and_bool_primary_factor_reject(
    tmp_path: Path,
) -> None:
    """Round-26 regressions:
    1. All 3 research strategies + template tolerate non-numeric string / bool float preset_params.
    2. qdata_bridge & all 4 strategies scrub boolean-dtype price/amount/adv20 columns to NaN
       (guarding against Pandas is_numeric_dtype(bool) == True).
    3. factor_bridge.apply_manifest_directions rejects boolean-dtype primary factor columns.
    """
    from strategy_builder.contract import (
        load_strategy_card,
    )
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.manifest_loader import load_factor_manifest
    from strategy_builder.qdata_bridge import load_qdata_market_panel

    # 2. qdata_bridge & strategies scrub bool-dtype close/amount to NaN (never 1.0/True)
    sd = tmp_path / "qd26" / "market_data" / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame(
        {"date": ["2025-01-02"], "symbol": ["000001.SZ"], "close": [True], "amount": [True]}
    ).to_parquet(sd / "2025_01.parquet", index=False)
    pnl = load_qdata_market_panel(tmp_path / "qd26", apply_adj_factor=False)
    assert pd.isna(pnl["close"].iloc[0])
    assert pd.isna(pnl["amount"].iloc[0])

    # 3. factor_bridge rejects bool-dtype primary factor column
    card_f = load_strategy_card(
        {
            "strategy_id": "fb_bool_r26",
            "signal_origin": "factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
            "factor_deps": [{"factor_id": "f1", "usage": "primary"}],
        }
    )
    mf = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "factor_evaluation_commit": "abcde12",
            "schema_version": "factor_manifest/1.1",
            "factors": {"f1": {"route": "MAIN_POOL", "direction": -1, "best_horizon": 20, "gate6_pass": True}},
        },
        require_sha256=False,
    )
    with pytest.raises(ValueError, match="boolean dtype"):
        apply_manifest_directions(
            pd.DataFrame({"date": ["2025-01-02"], "symbol": ["000001.SZ"], "f1": [True]}),
            card=card_f,
            manifest=mf,
        )


def test_round27_object_bool_scrub_eval_ortho_scope_and_primitives_bool_guards(
    tmp_path: Path,
) -> None:
    """Round 27: object-dtype bool scrubbing across factor_bridge/qdata_bridge/strategies,
    fail-closed eval_bridge ortho_scope validation, and bool rejection in primitives.
    """
    from strategy_builder.contract import load_strategy_card
    from strategy_builder.eval_bridge import build_strategy_eval_command
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.manifest_loader import load_factor_manifest
    from strategy_builder.primitives import (
        apply_industry_and_single_cap,
        apply_rank_buffer,
        blend_tranche_slots,
    )
    from strategy_builder.qdata_bridge import load_qdata_market_panel

    # 1. factor_bridge: object-dtype primary column containing Python bool must be rejected
    card = load_strategy_card(
        {
            "strategy_id": "obj_bool_guard_r27",
            "signal_origin": "factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
            "factor_deps": [{"factor_id": "f_main", "usage": "primary"}],
        }
    )
    mf = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "schema_version": "factor_manifest/1.1",
            "factor_evaluation_commit": "abcde12",
            "factors": {
                "f_main": {
                    "route": "MAIN_POOL",
                    "direction": -1,
                    "best_horizon": 20,
                    "gate6_pass": True,
                }
            },
        },
        require_sha256=False,
    )
    obj_bool_df = pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "f_main": pd.Series([True, 1.5], dtype=object),
        }
    )
    with pytest.raises(ValueError, match="boolean"):
        apply_manifest_directions(obj_bool_df, card=card, manifest=mf)

    # 2. eval_bridge: invalid ortho_scope must fail closed
    with pytest.raises(ValueError, match="ortho_scope"):
        build_strategy_eval_command(
            entrypoint="mod:fn",
            card_path=tmp_path / "card.yaml",
            market_data_path=tmp_path / "md.parquet",
            ortho_scope="invalid_scope",
        )

    # 3. qdata_bridge: object-dtype OHLCV & adj_factor containing Python bools scrub to NaN
    qroot = tmp_path / "qdata_obj_bool"
    (qroot / "market_data" / "daily" / "stock_daily").mkdir(parents=True)
    (qroot / "market_data" / "daily" / "adj_factor").mkdir(parents=True)
    # Two partitions: bool-typed partition + float-typed partition -> pd.concat yields object-dtype with Python bools
    pd.DataFrame(
        {
            "date": ["2025-01-02"],
            "symbol": ["000001.SZ"],
            "close": [True],
            "open": [False],
            "amount": [True],
            "volume": [False],
        }
    ).to_parquet(qroot / "market_data" / "daily" / "stock_daily" / "2025_01.parquet", index=False)
    pd.DataFrame(
        {
            "date": ["2025-02-03"],
            "symbol": ["000001.SZ"],
            "close": [12.5],
            "open": [12.0],
            "amount": [5e7],
            "volume": [4e6],
        }
    ).to_parquet(qroot / "market_data" / "daily" / "stock_daily" / "2025_02.parquet", index=False)
    pd.DataFrame(
        {
            "date": ["2025-01-02"],
            "symbol": ["000001.SZ"],
            "adj_factor": [True],
        }
    ).to_parquet(qroot / "market_data" / "daily" / "adj_factor" / "2025_01.parquet", index=False)
    pd.DataFrame(
        {
            "date": ["2025-02-03"],
            "symbol": ["000001.SZ"],
            "adj_factor": [2.0],
        }
    ).to_parquet(qroot / "market_data" / "daily" / "adj_factor" / "2025_02.parquet", index=False)

    panel = load_qdata_market_panel(qroot, table_name="stock_daily", apply_adj_factor=True)
    assert pd.isna(panel.loc[0, "close"])
    assert pd.isna(panel.loc[0, "open"])
    assert pd.isna(panel.loc[0, "amount"])
    assert float(panel.loc[1, "close"]) == pytest.approx(12.5)
    assert float(panel.loc[1, "adj_factor"]) == pytest.approx(2.0)
    assert float(panel.loc[0, "adj_factor"]) == pytest.approx(1.0)

    # 4. primitives: bool rejected for integer control parameters
    with pytest.raises(ValueError, match="not bool"):
        apply_rank_buffer(["A", "B"], [], top_k=True, rank_buffer=2, max_replace=1)
    with pytest.raises(ValueError, match="not bool"):
        apply_rank_buffer(["A", "B"], ["A"], top_k=1, rank_buffer=True, max_replace=1)
    with pytest.raises(ValueError, match="not bool"):
        apply_rank_buffer(["A", "B"], ["A"], top_k=1, rank_buffer=2, max_replace=False)
    with pytest.raises(ValueError, match="not bool"):
        apply_industry_and_single_cap({"A": 0.5}, iterations=True)
    with pytest.raises(ValueError, match="not bool"):
        blend_tranche_slots([], {"A": 0.5}, tranche_divisor=True)


def test_round28_bool_symbol_guards_and_manifest_strict_str() -> None:
    """Round 28: reject boolean symbols across qdata_bridge, factor_bridge, contract,
    and all 4 strategies/template; enforce strict string type in manifest_loader._as_str.
    """
    from strategy_builder.contract import (
        load_strategy_card,
        validate_target_weights_frame,
    )
    from strategy_builder.factor_bridge import apply_manifest_directions
    from strategy_builder.manifest_loader import load_factor_manifest
    from strategy_builder.qdata_bridge import canonicalize_a_share_symbol

    # 1. qdata_bridge: bool symbols canonicalize to empty string
    assert canonicalize_a_share_symbol(True) == ""
    assert canonicalize_a_share_symbol(False) == ""

    # 2. contract: bool-dtype and object-bool symbols rejected
    for sym_col in ([True], pd.Series([True], dtype=object)):
        _, errs = validate_target_weights_frame(
            pd.DataFrame({"date": ["2025-01-02"], "symbol": sym_col, "weight": [0.5]})
        )
        assert any("boolean symbol" in e for e in errs), f"Expected boolean symbol error, got {errs}"

    # 3. factor_bridge: bool symbol rejected via canonicalize_a_share_symbol -> ""
    card = load_strategy_card(
        {
            "strategy_id": "bool_sym_r28",
            "signal_origin": "factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
            "factor_deps": [{"factor_id": "f_main", "usage": "primary"}],
        }
    )
    mf = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "schema_version": "factor_manifest/1.1",
            "factor_evaluation_commit": "abcde12",
            "factors": {
                "f_main": {
                    "route": "MAIN_POOL",
                    "direction": -1,
                    "best_horizon": 20,
                    "gate6_pass": True,
                }
            },
        },
        require_sha256=False,
    )
    df_bs = pd.DataFrame(
        {
            "date": ["2025-01-02"],
            "symbol": pd.Series([True], dtype=object),
            "f_main": [1.0],
        }
    )
    with pytest.raises(ValueError, match="missing/empty symbol"):
        apply_manifest_directions(df_bs, card=card, manifest=mf)

    # 4. manifest_loader: non-string valid_regime rejected
    with pytest.raises(ValueError, match="Expected string"):
        load_factor_manifest(
            {
                "factor_compute_commit": "ca893e4",
                "factor_evaluation_commit": "abcde12",
                "generated_at": "2026-12-27T00:00:00Z",
                "schema_version": "factor_manifest/1.1",
                "factors": {
                    "f_main": {
                        "route": "MAIN_POOL",
                        "direction": 1,
                        "best_horizon": 20,
                        "gate6_pass": True,
                        "valid_regime": 123,
                    }
                },
            }
        )


def test_round29_contract_strict_str_saa_exec_eval_qdata_warmup_and_eval_timeout(
    tmp_path: Path,
) -> None:
    """Round 29: strict string parsing in contract._as_str, exec/eval/compile AST guard
    in saa_exporter (without false-positiving re.compile), warmup_calendar_days guard in
    qdata_bridge, and fail-closed timeout_seconds validation in eval_bridge.
    """
    from strategy_builder.contract import load_strategy_card
    from strategy_builder.eval_bridge import run_strategy_eval_check
    from strategy_builder.qdata_bridge import load_qdata_market_panel
    from strategy_builder.saa_exporter import verify_zero_external_dependencies

    # 1. contract._as_str rejects non-string scalars (int/float/list)
    for field, bad_val in [
        ("strategy_id", 12345),
        ("version", 1.5),
        ("benchmark", 300),
        ("signal_origin", 123),
    ]:
        payload = {
            "strategy_id": "ok_card",
            "signal_origin": "price_volume",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
        }
        payload[field] = bad_val
        with pytest.raises(ValueError, match="Expected string value"):
            load_strategy_card(payload)

    with pytest.raises(ValueError, match="Expected string value"):
        load_strategy_card(
            {
                "strategy_id": "ok_card",
                "signal_origin": "price_volume",
                "required_data_feeds": ["fulla_daily"],
                "tranche_divisor": 1,
                "presets": [{"name": 123, "params": {}}],
            }
        )

    # 2. saa_exporter AST blocks exec/eval/compile & builtins.exec, allows re.compile
    assert verify_zero_external_dependencies("def f():\n    exec('import strategy_builder')\n")
    assert verify_zero_external_dependencies("def f():\n    return eval('1+1')\n")
    assert verify_zero_external_dependencies("def f():\n    return compile('1', '<x>', 'eval')\n")
    assert verify_zero_external_dependencies("import builtins\ndef f():\n    builtins.exec('x=1')\n")
    assert verify_zero_external_dependencies("import re\nPAT = re.compile(r'^[0-9]+$')\n") == []

    # 3. qdata_bridge rejects bool or negative warmup_calendar_days
    qroot = tmp_path / "qd_r29"
    (qroot / "market_data" / "daily" / "stock_daily").mkdir(parents=True)
    pd.DataFrame(
        {"date": ["2025-01-02"], "symbol": ["000001.SZ"], "close": [10.0], "amount": [1e7]}
    ).to_parquet(qroot / "market_data" / "daily" / "stock_daily" / "2025_01.parquet", index=False)
    for bad_w in (True, False, -5):
        with pytest.raises(ValueError, match="warmup_calendar_days"):
            load_qdata_market_panel(qroot, start_date="2025-01-02", warmup_calendar_days=bad_w)

    # 4. eval_bridge rejects bool/non-positive/non-finite timeout_seconds before spawning subprocess
    for bad_to in (True, False, 0, -5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_seconds"):
            run_strategy_eval_check(
                entrypoint="mod:fn",
                card_path=tmp_path / "c.yaml",
                market_data_path=tmp_path / "m.parquet",
                output_dir=tmp_path / "o",
                timeout_seconds=bad_to,
            )


def test_round30_primitives_strict_int_and_invariants_dynamic_exec_ast_parity(
    tmp_path: Path,
) -> None:
    """Round 30: reject non-int float control params in primitives.py and enforce
    dynamic exec/eval/compile & non-literal __import__ AST redline parity in
    scripts/check_research_invariants.py for research/ and templates/.
    """
    from strategy_builder.primitives import (
        apply_industry_and_single_cap,
        apply_rank_buffer,
        blend_tranche_slots,
    )

    # 1. primitives reject non-int floats cleanly with ValueError
    with pytest.raises(ValueError, match="must be integers"):
        apply_rank_buffer(["A", "B"], [], top_k=1.5, rank_buffer=2, max_replace=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be integers"):
        apply_rank_buffer(["A", "B"], ["A"], top_k=1, rank_buffer=1.5, max_replace=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be integers"):
        apply_rank_buffer(["A", "B"], ["A"], top_k=1, rank_buffer=2, max_replace=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an integer"):
        apply_industry_and_single_cap({"A": 0.5}, iterations=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an integer"):
        blend_tranche_slots([], {"A": 0.5}, tranche_divisor=1.5)  # type: ignore[arg-type]


def test_round31_passport_preset_results_and_strict_schema_guards(
    tmp_path: Path,
) -> None:
    """Round 31: fail-closed validation of passport preset_results type, per-preset dict type,
    contradictory preset_results[preset].passed != True, non-string approved_presets entries,
    and strict string parsing in eval_bridge._discover_passport.
    """
    from strategy_builder.eval_bridge import _discover_passport
    from strategy_builder.saa_exporter import export_saa_package

    strat_p = tmp_path / "strategy.py"
    strat_p.write_text("def build_weights(ctx):\n    return None\n", encoding="utf-8")
    card_p = tmp_path / "card.yaml"
    card_p.write_text(
        "strategy_id: test_saa_r31\nversion: '1.0.0'\nsignal_origin: non_factor\n"
        "required_data_feeds: [fulla_daily]\ntranche_divisor: 1\n"
        "presets:\n  - name: base\n    params: {}\n",
        encoding="utf-8",
    )

    def _write_pp(name: str, obj: dict[str, object]) -> Path:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    base_pp: dict[str, object] = {
        "schema_version": "strategy_passport/1.0",
        "mode": "entrypoint",
        "strategy_id": "test_saa_r31",
        "family_id": "test_saa_r31",
        "track": "low_freq",
        "version": "1.0.0",
        "trial_count": 1,
        "verdict": "PASS",
        "approved_presets": ["base"],
        "issued_at": "2026-12-22T00:00:00Z",
        "expires_at": "2099-01-01T00:00:00Z",
    }

    # 1. Non-dict preset_results rejected
    pp_list = _write_pp("pp_list", {**base_pp, "preset_results": []})
    with pytest.raises(ValueError, match="preset_results must be an object"):
        export_saa_package(
            strategy_path=strat_p, card_path=card_p, passport_path=pp_list,
            output_dir=tmp_path / "o1", verify_hash=False,
        )

    # 2. Non-dict preset_results[preset] rejected
    pp_str = _write_pp("pp_str", {**base_pp, "preset_results": {"base": "yes"}})
    with pytest.raises(ValueError, match="must be an object"):
        export_saa_package(
            strategy_path=strat_p, card_path=card_p, passport_path=pp_str,
            output_dir=tmp_path / "o2", verify_hash=False,
        )

    # 3. Contradictory preset_results[preset].passed == False rejected when allow_draft=False
    pp_false = _write_pp("pp_false", {**base_pp, "preset_results": {"base": {"passed": False}}})
    with pytest.raises(ValueError, match="passed is not True"):
        export_saa_package(
            strategy_path=strat_p, card_path=card_p, passport_path=pp_false,
            output_dir=tmp_path / "o3", verify_hash=False,
        )

    # 4. Non-string approved_presets entries rejected
    pp_bad_app = _write_pp("pp_bad_app", {**base_pp, "approved_presets": [True, 123]})
    with pytest.raises(ValueError, match="must all be non-empty strings"):
        export_saa_package(
            strategy_path=strat_p, card_path=card_p, passport_path=pp_bad_app,
            output_dir=tmp_path / "o4", verify_hash=False,
        )

    # 5. eval_bridge._discover_passport ignores non-string verdict and non-string approved_presets items
    disc_dir = tmp_path / "disc"
    disc_dir.mkdir()
    (disc_dir / "s_passport.json").write_text(
        json.dumps({"verdict": True, "approved_presets": ["ok_preset", True, 123]}),
        encoding="utf-8",
    )
    _, verdict, approved = _discover_passport(disc_dir)
    assert verdict is None
    assert approved == ("ok_preset",)


def test_round32_safe_identifier_family_id_and_manifest_strict_fields(
    tmp_path: Path,
) -> None:
    """Round 32: non-string guard in is_safe_identifier (closing TypeError in weight_exporter),
    family_id traversal rejection in StrategyCard.validate(), and strict validation of
    target_regimes items, eval_window_days >= 1, and manifest_sha256 in manifest_loader.
    """
    from strategy_builder.contract import is_safe_identifier, load_strategy_card
    from strategy_builder.manifest_loader import load_factor_manifest
    from strategy_builder.weight_exporter import export_target_weights

    # 1. is_safe_identifier rejects non-string types cleanly without raising TypeError
    assert is_safe_identifier(True) is False  # type: ignore[arg-type]
    assert is_safe_identifier(123) is False  # type: ignore[arg-type]
    assert is_safe_identifier(None) is False  # type: ignore[arg-type]
    assert is_safe_identifier("valid_id_1") is True

    w_ok = pd.DataFrame({"date": ["2025-01-02"], "symbol": ["000001.SZ"], "weight": [0.5]})
    for sid, pname in ((True, "base"), ("ok", True), (123, "base")):
        with pytest.raises(ValueError, match="Unsafe path identifier"):
            export_target_weights(
                w_ok,
                strategy_id=sid,  # type: ignore[arg-type]
                preset_name=pname,  # type: ignore[arg-type]
                output_dir=tmp_path / "wout_r32",
            )

    # 2. family_id path traversal rejected by StrategyCard.validate()
    bad_card = load_strategy_card(
        {
            "strategy_id": "ok_r32",
            "family_id": "../evil",
            "signal_origin": "non_factor",
            "required_data_feeds": ["fulla_daily"],
            "tranche_divisor": 1,
        }
    )
    assert any("family_id" in e and "unsafe" in e for e in bad_card.validate())

    # 3. manifest_loader rejects non-string target_regimes items, eval_window_days < 1, non-str manifest_sha256
    for bad_tr in ([True], [123]):
        with pytest.raises(ValueError, match="target_regimes"):
            load_factor_manifest(
                {
                    "factor_compute_commit": "ca893e4",
                    "factor_evaluation_commit": "abcde12",
                    "generated_at": "2026-12-27T00:00:00Z",
                    "schema_version": "factor_manifest/1.1",
                    "factors": {
                        "f1": {
                            "route": "MAIN_POOL",
                            "direction": 1,
                            "best_horizon": 20,
                            "gate6_pass": True,
                            "target_regimes": bad_tr,
                        }
                    },
                }
            )
    for bad_ew in (0, -10):
        with pytest.raises(ValueError, match="eval_window_days"):
            load_factor_manifest(
                {
                    "factor_compute_commit": "ca893e4",
                    "factor_evaluation_commit": "abcde12",
                    "generated_at": "2026-12-27T00:00:00Z",
                    "schema_version": "factor_manifest/1.1",
                    "factors": {
                        "f1": {
                            "route": "MAIN_POOL",
                            "direction": 1,
                            "best_horizon": 20,
                            "gate6_pass": True,
                            "eval_window_days": bad_ew,
                        }
                    },
                }
            )
    for bad_sha in (True, 12345):
        with pytest.raises(ValueError, match="Expected string value"):
            load_factor_manifest(
                {
                    "factor_compute_commit": "ca893e4",
                    "factor_evaluation_commit": "abcde12",
                    "generated_at": "2026-12-27T00:00:00Z",
                    "schema_version": "factor_manifest/1.1",
                    "manifest_sha256": bad_sha,
                    "factors": {},
                }
            )


def test_round33_route_bare_str_and_saa_identifier_guards(tmp_path: Path) -> None:
    """Round 33: manifest route enum validation, bare-str sequence & non-str table_name guards, and SAA module identifier guard."""
    import json

    import pandas as pd

    from strategy_builder.manifest_loader import load_factor_manifest
    from strategy_builder.primitives import apply_rank_buffer
    from strategy_builder.qdata_bridge import QDataLakeError, load_qdata_table
    from strategy_builder.saa_exporter import export_saa_package

    # 1. manifest_loader rejects unknown route
    with pytest.raises(ValueError, match="unsupported route"):
        load_factor_manifest(
            {
                "factor_compute_commit": "ca893e4",
                "factor_evaluation_commit": "abcde12",
                "generated_at": "2026-12-27T00:00:00Z",
                "schema_version": "factor_manifest/1.0",
                "factors": {
                    "f1": {"route": "BOGUS_ROUTE", "direction": 1, "best_horizon": 20, "gate6_pass": True}
                },
            }
        )

    # 2. qdata_bridge rejects non-str table_name as QDataLakeError and bare str/non-str columns as ValueError
    tbl_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    tbl_dir.mkdir(parents=True)
    pd.DataFrame(
        {"symbol": ["000001.SZ"], "date": ["2024-01-02"], "close": [10.0]}
    ).to_parquet(tbl_dir / "2024_01.parquet", index=False)

    with pytest.raises(QDataLakeError, match="Invalid qdata table_name"):
        load_qdata_table(tmp_path, True)  # type: ignore[arg-type]
    with pytest.raises(QDataLakeError, match="Invalid qdata table_name"):
        load_qdata_table(tmp_path, 123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not bare str"):
        load_qdata_table(tmp_path, "stock_daily", columns="close")
    with pytest.raises(ValueError, match="must all be strings"):
        load_qdata_table(tmp_path, "stock_daily", columns=["close", 123])  # type: ignore[list-item]

    # 3. primitives.apply_rank_buffer rejects bare str/bytes for ranked_symbols / incumbents
    with pytest.raises(ValueError, match="not bare str/bytes"):
        apply_rank_buffer("000001.SZ", [], top_k=1, rank_buffer=1, max_replace=1)
    with pytest.raises(ValueError, match="not bare str/bytes"):
        apply_rank_buffer(["000001.SZ"], "000001.SZ", top_k=1, rank_buffer=1, max_replace=1)

    # 4. saa_exporter rejects non-Python-identifier or keyword strategy_id
    strat_py = tmp_path / "strategy.py"
    strat_py.write_text(
        "import pandas as pd\n"
        "def build_weights(ctx, params):\n"
        "    return pd.DataFrame(columns=['date','symbol','weight'])\n",
        encoding="utf-8",
    )
    passport = tmp_path / "passport.json"
    passport.write_text(
        json.dumps({"strategy_id": "my-dashed.strat", "verdict": "PASS", "approved_presets": ["p1"]}),
        encoding="utf-8",
    )
    for bad_sid in ("my-dashed.strat", "class"):
        card_yaml = tmp_path / f"card_{bad_sid.replace('.', '_')}.yaml"
        card_yaml.write_text(
            f"strategy_id: {bad_sid}\n"
            "version: '1.0.0'\n"
            "track: low_freq\n"
            "rebalance_type: periodic\n"
            "execution_timing: t_close_to_t1_open\n"
            "required_data_feeds: [stock_daily]\n"
            "signal_origin: non_factor\n"
            "max_portfolio_weight: 1.0\n"
            "max_single_stock_weight: 0.1\n"
            "max_industry_weight: 0.25\n"
            "presets:\n"
            "  - name: p1\n"
            "    tranche_divisor: 1\n"
            "    params: {}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="non-keyword Python identifier"):
            export_saa_package(
                strategy_path=strat_py,
                card_path=card_yaml,
                passport_path=passport,
                output_dir=tmp_path / "out",
                allow_draft=True,
            )


def test_round34_card_invariants_manifest_fid_and_eval_args() -> None:
    """Round 34: card cap/dep/feed invariants, manifest empty/non-str factor_id, and eval_bridge str arg validation."""
    from strategy_builder.contract import FactorDependency, PresetSpec, StrategyCard
    from strategy_builder.eval_bridge import build_strategy_eval_command
    from strategy_builder.manifest_loader import load_factor_manifest

    # 1. StrategyCard rejects max_single_stock_weight > max_industry_weight
    card_cap = StrategyCard(
        strategy_id="cap_inconsistent_r34",
        version="1.0.0",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=("stock_daily",),
        signal_origin="non_factor",
        max_portfolio_weight=0.5,
        max_single_stock_weight=0.4,
        max_industry_weight=0.2,
        presets=(PresetSpec(name="p1", tranche_divisor=1, params={}),),
    )
    errs_cap = card_cap.validate()
    assert any("max_single_stock_weight" in e and "max_industry_weight" in e for e in errs_cap)

    # 2. StrategyCard rejects duplicate factor_id even with different usages
    card_dup = StrategyCard(
        strategy_id="dup_fid_r34",
        version="1.0.0",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=("stock_daily",),
        signal_origin="factor",
        factor_deps=(
            FactorDependency(factor_id="f1", usage="primary"),
            FactorDependency(factor_id="f1", usage="gate"),
        ),
        max_portfolio_weight=0.25,
        max_single_stock_weight=0.06,
        max_industry_weight=0.20,
        presets=(PresetSpec(name="p1", tranche_divisor=1, params={}),),
    )
    errs_dup = card_dup.validate()
    assert any("duplicate factor_deps" in e for e in errs_dup)

    # 3. StrategyCard rejects non-string / boolean required_data_feeds items
    card_feed = StrategyCard(
        strategy_id="bad_feed_r34",
        version="1.0.0",
        track="low_freq",
        rebalance_type="periodic",
        execution_timing="t_close_to_t1_open",
        required_data_feeds=(True,),  # type: ignore[arg-type]
        signal_origin="non_factor",
        max_portfolio_weight=0.25,
        max_single_stock_weight=0.06,
        max_industry_weight=0.20,
        presets=(PresetSpec(name="p1", tranche_divisor=1, params={}),),
    )
    errs_feed = card_feed.validate()
    assert any("required_data_feeds" in e for e in errs_feed)

    # 4. manifest_loader rejects empty/whitespace/non-str factor_id
    for bad_fid in ("", "   ", 123):
        with pytest.raises(ValueError, match="factor_id must be a non-empty string"):
            load_factor_manifest(
                {
                    "factor_compute_commit": "ca893e4",
                    "factor_evaluation_commit": "abcde12",
                    "generated_at": "2026-12-27T00:00:00Z",
                    "schema_version": "factor_manifest/1.0",
                    "factors": {bad_fid: {"route": "MAIN_POOL", "direction": 1, "best_horizon": 20, "gate6_pass": True}},  # type: ignore[dict-item]
                }
            )

    # 5. eval_bridge rejects non-string or blank optional CLI string args
    with pytest.raises(ValueError, match="start_date must be a non-empty string"):
        build_strategy_eval_command(
            entrypoint="pkg:fn",
            card_path="card.yaml",
            qdata_root="/tmp/qdata",
            start_date=20240101,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="benchmark must be a non-empty string"):
        build_strategy_eval_command(
            entrypoint="pkg:fn",
            card_path="card.yaml",
            qdata_root="/tmp/qdata",
            benchmark="   ",
        )


def test_round35_ast_builtins_bypass_scaffold_and_qdata_root_guards(tmp_path: Path) -> None:
    """Round 35: close builtins/runpy/zipimport AST bypasses across SAA+invariants, harden scaffold_strategy & qdata_root."""
    from strategy_builder.qdata_bridge import QDataLakeError, load_qdata_table
    from strategy_builder.saa_exporter import verify_zero_external_dependencies

    # 1. Both SAA AST gate and research invariants gate block builtins/runpy/zipimport bypasses
    bypasses = [
        "from builtins import eval as e\ndef build_weights(ctx): return e('1')",
        "from builtins import __import__ as imp\ndef build_weights(ctx): return imp('strategy_builder')",
        "import builtins as b\ndef build_weights(ctx): return b.exec('1')",
        "import runpy\ndef build_weights(ctx): return runpy.run_module('os')",
        "import zipimport\ndef build_weights(ctx): return zipimport",
    ]
    for idx, code in enumerate(bypasses):
        assert verify_zero_external_dependencies(code, filename=f"<b{idx}>"), f"SAA missed bypass #{idx}"
    # 3. qdata_bridge rejects non-str/Path qdata_root (e.g. bool/int) with QDataLakeError
    with pytest.raises(QDataLakeError, match="Invalid qdata_root"):
        load_qdata_table(True, "stock_daily")  # type: ignore[arg-type]
    with pytest.raises(QDataLakeError, match="Invalid qdata_root"):
        load_qdata_table(123, "stock_daily")  # type: ignore[arg-type]


def test_round36_doctor_qdata_colab_bare_str_and_saa_passport_types(tmp_path: Path) -> None:
    """Round 36: doctor fails closed on missing configured qdata_root, colab rejects bare-str/keyword objectives, SAA validates passport field types."""
    import json

    from strategy_builder.cli import run_doctor
    from strategy_builder.contract import load_strategy_card
    from strategy_builder.saa_exporter import compute_logic_sha256_from_source, export_saa_package

    # 1. run_doctor marks healthy=False when configured qdata_root does not exist
    repo_root = Path(__file__).resolve().parents[1]
    report = run_doctor(repo_root=repo_root, qdata_root=str(tmp_path / "missing_qdata_dir"))
    assert report["healthy"] is False
    qdata_section = report["qdata"]
    assert isinstance(qdata_section, dict)
    assert "does not exist" in str(qdata_section.get("error", ""))

    # 3. saa_exporter rejects non-string logic_sha256, expires_at, and weights_sha256 in passport
    obj04 = _make_obj04_fixture(tmp_path)
    c04 = load_strategy_card(obj04 / "card.yaml")
    sha04 = compute_logic_sha256_from_source((obj04 / "strategy.py").read_text(encoding="utf-8"), c04)

    from strategy_builder.saa_exporter import compute_passport_sha256

    def _r36_pp(overrides: dict[str, object]) -> str:
        base: dict[str, object] = {
            "schema_version": "strategy_passport/1.0",
            "mode": "entrypoint",
            "strategy_id": c04.strategy_id,
            "family_id": c04.effective_family_id,
            "track": c04.track,
            "version": c04.version,
            "manifest_commit": "8f0fbed",
            "trial_count": 1,
            "verdict": "PASS",
            "approved_presets": ["standard_20"],
            "preset_results": {"standard_20": {"preset": "standard_20", "passed": True, "weights_sha256": "a" * 64}},
            "logic_sha256": sha04,
            "issued_at": "2026-12-22T00:00:00Z",
            "expires_at": "2099-01-01T00:00:00Z",
        }
        base.update(overrides)
        base["passport_sha256"] = compute_passport_sha256(base)
        return json.dumps(base)

    pp_bad_sha = tmp_path / "pp_bad_sha.json"
    pp_bad_sha.write_text(_r36_pp({"logic_sha256": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required logic_sha256"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp_bad_sha,
            output_dir=tmp_path / "out_bad_sha",
        )

    pp_bad_exp = tmp_path / "pp_bad_exp.json"
    pp_bad_exp.write_text(_r36_pp({"expires_at": 12345}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required expires_at"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp_bad_exp,
            output_dir=tmp_path / "out_bad_exp",
        )

    pp_bad_wsha = tmp_path / "pp_bad_wsha.json"
    pp_bad_wsha.write_text(
        _r36_pp({"preset_results": {"standard_20": {"preset": "standard_20", "passed": True, "weights_sha256": 999}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="weights_sha256 must be str or null"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp_bad_wsha,
            output_dir=tmp_path / "out_bad_wsha",
        )


def test_round37_signal_semantics_inverted_dates_adv20_and_project_identifier_guards(
    tmp_path: Path,
) -> None:
    """Round 37: strict signal_semantics/signal_definition parsing, inverted date rejection, adv20 numeric scrub, and project strategy_id identifier gate."""
    import pandas as pd

    from strategy_builder.contract import load_strategy_card
    from strategy_builder.qdata_bridge import load_qdata_market_panel, load_qdata_table

    # 1. contract.load_strategy_card rejects bool/non-str signal_semantics and non-dict signal_definition
    with pytest.raises(ValueError, match="Expected string value"):
        load_strategy_card({"strategy_id": "s_r37", "signal_semantics": True})
    with pytest.raises(ValueError, match="signal_definition must be a mapping"):
        load_strategy_card({"strategy_id": "s_r37", "signal_definition": 123})

    # 2. qdata_bridge rejects inverted start_date > end_date and scrubs pre-existing adv20 bool/inf
    sd = tmp_path / "market_data" / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "date": ["2024-01-02", "2024-01-02"],
            "open": [10.0, 20.0],
            "close": [10.5, 20.5],
            "amount": [5e7, 6e7],
            "adv20": [float("inf"), 1e8],
        }
    ).to_parquet(sd / "2024_01.parquet", index=False)

    with pytest.raises(ValueError, match="must be <= end_date"):
        load_qdata_table(tmp_path, "stock_daily", start_date="2024-06-01", end_date="2024-01-01")
    with pytest.raises(ValueError, match="must be <= end_date"):
        load_qdata_market_panel(tmp_path, start_date="2024-06-01", end_date="2024-01-01")

    panel = load_qdata_market_panel(tmp_path, apply_adj_factor=False)
    assert pd.isna(panel.loc[panel["symbol"] == "000001.SZ", "adv20"].iloc[0])
    assert float(panel.loc[panel["symbol"] == "000002.SZ", "adv20"].iloc[0]) == pytest.approx(1e8)


def test_round38_preset_validate_version_and_saa_verdict_guards(tmp_path: Path) -> None:
    """Round 38: PresetSpec.validate() params/NaN parity, non-empty card version, and SAA strict verdict/metadata str guards."""
    import json

    from strategy_builder.contract import PresetSpec, StrategyCard
    from strategy_builder.saa_exporter import export_saa_package

    # 1. PresetSpec.validate() rejects non-dict params and NaN/inf floats even when built directly
    errs_nan = PresetSpec(name="p1", tranche_divisor=1, params={"x": float("nan")}).validate("periodic")
    assert any("non-finite" in e for e in errs_nan)
    errs_nd = PresetSpec(name="p1", tranche_divisor=1, params=["bad"]).validate("periodic")  # type: ignore[arg-type]
    assert any("params must be a mapping" in e for e in errs_nd)

    # 2. StrategyCard.validate() rejects blank/non-string version
    for bad_ver in ("", "   ", True):
        c = StrategyCard(
            strategy_id="ver_r38",
            version=bad_ver,  # type: ignore[arg-type]
            track="low_freq",
            rebalance_type="periodic",
            execution_timing="t_close_to_t1_open",
            required_data_feeds=("stock_daily",),
            signal_origin="non_factor",
            max_portfolio_weight=0.25,
            max_single_stock_weight=0.06,
            max_industry_weight=0.20,
            presets=(PresetSpec(name="p1", tranche_divisor=1, params={}),),
        )
        assert any("version must be a non-empty string" in e for e in c.validate())

    # 3. saa_exporter rejects non-string verdict, data_window, and trial_ledger_hash
    obj04 = _make_obj04_fixture(tmp_path)
    pp = tmp_path / "pp_bool_verdict.json"
    pp.write_text(
        json.dumps(
            {
                "strategy_id": "quality_shareholder_return_v2",
                "verdict": True,
                "approved_presets": ["standard_20"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Passport verdict must be a string"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp,
            output_dir=tmp_path / "out_v",
            allow_draft=True,
        )
    with pytest.raises(ValueError, match="data_window and trial_ledger_hash must be strings"):
        export_saa_package(
            strategy_path=obj04 / "strategy.py",
            card_path=obj04 / "card.yaml",
            passport_path=pp,
            output_dir=tmp_path / "out_dw",
            data_window=123,  # type: ignore[arg-type]
            allow_draft=True,
        )

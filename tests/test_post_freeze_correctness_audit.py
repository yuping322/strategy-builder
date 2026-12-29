"""Post-freeze deep correctness audit counterexample & regression tests.

Covers:
1. Official StrategyPassport contract enforcement in saa_exporter (BUG-01..BUG-05)
2. StrategyCard validation parity with strategy-evaluation (BUG-06)
3. Weight validation, symbol canonicalization, risk budget & trading-day guards (BUG-07)
4. Primitives None/blank industry handling (BUG-08)
5. Deterministic sorting & input-order invariance (BUG-09)
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from strategy_builder.contract import (
    FactorDependency,
    PresetSpec,
    StrategyCard,
    compute_weights_sha256,
    load_strategy_card,
    validate_target_weights_frame,
)
from strategy_builder.primitives import apply_industry_and_single_cap
from strategy_builder.saa_exporter import (
    compute_logic_sha256_from_source,
    export_saa_package,
)
from strategy_builder.weight_exporter import export_target_weights
from tests.fixtures import write_synthetic_strategy_fixture, write_weights_evidence


def _sign_passport(payload: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != "passport_sha256"}
    canonical = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
        allow_nan=False,
    )
    signed = dict(body)
    signed["passport_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return signed


def _make_valid_passport(
    strat_path: Path,
    card_path: Path,
    *,
    overrides: dict[str, Any] | None = None,
    drop_keys: tuple[str, ...] = (),
    sign: bool = True,
) -> dict[str, Any]:
    card = load_strategy_card(card_path)
    src = strat_path.read_text(encoding="utf-8")
    logic_sha = compute_logic_sha256_from_source(src, card)
    now = datetime(2026, 12, 22, 6, 0, 0, tzinfo=UTC)
    payload: dict[str, Any] = {
        "schema_version": "strategy_passport/1.0",
        "mode": "entrypoint",
        "verdict": "PASS",
        "strategy_id": card.strategy_id,
        "family_id": card.effective_family_id,
        "track": card.track,
        "version": card.version,
        "orthogonality_scope": "incremental",
        "logic_sha256": logic_sha,
        "bundle_version": "v2026.12",
        "manifest_commit": "8f0fbed" if card.signal_origin == "factor" else None,
        "trial_count": 3,
        "approved_presets": [card.presets[0].name],
        "rejected_presets": {},
        "preset_results": {
            card.presets[0].name: {
                "preset": card.presets[0].name,
                "passed": True,
                **write_weights_evidence(strat_path.parent.parent),
                "fill_ratio_50w": 0.96,
                "fill_ratio_100w": 0.98,
                "excess_cagr_2x": 0.14,
                "ann_turnover_1way": 3.0,
                "nw_alpha_ann": 0.15,
                "nw_tstat": 2.4,
                "pbo_cscv": 0.20,
                "dsr": 0.90,
                "max_corr": 0.22,
                "delta_sharpe_full": 0.12,
                "delta_mdd_full": -0.01,
                "delta_sharpe_fpe": 0.09,
            }
        },
        "recommended_weight_range": [0.05, 0.15],
        "soft_warnings": [],
        "reasons": [],
        "max_portfolio_weight": card.max_portfolio_weight,
        "max_gross_capacity_cny": card.max_gross_capacity_cny,
        "issued_at": now.isoformat(),
        "expires_at": (now + timedelta(days=90)).isoformat(),
    }
    if overrides:
        payload.update(overrides)
    for k in drop_keys:
        payload.pop(k, None)
    return _sign_passport(payload) if sign else payload


def _write_json(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


class TestPassportContractEnforcement:
    """BUG-01..BUG-05: Formal SAA export must match strategy-evaluation official Passport contract."""

    def test_rejects_missing_passport_sha256_and_preset_results(self, tmp_path: Path) -> None:
        """Exact reproduced counterexample: missing passport_sha256 & preset_results must NOT be ADMITTED."""
        strat_py, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fx")
        pp_data = _make_valid_passport(
            strat_py,
            card_yaml,
            drop_keys=("passport_sha256", "preset_results"),
            sign=False,
        )
        pp = _write_json(tmp_path / "pp_missing.json", pp_data)
        with pytest.raises(ValueError, match="passport_sha256|preset_results"):
            export_saa_package(
                strategy_path=strat_py,
                card_path=card_yaml,
                passport_path=pp,
                output_dir=tmp_path / "out",
                now_utc=datetime(2026, 12, 23, tzinfo=UTC),
            )

    def test_rejects_tampered_passport_sha256(self, tmp_path: Path) -> None:
        strat_py, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fx")
        pp_data = _make_valid_passport(strat_py, card_yaml, sign=True)
        pp_data["trial_count"] = 999  # tamper after signing
        pp = _write_json(tmp_path / "pp_tampered.json", pp_data)
        with pytest.raises(ValueError, match="passport_sha256"):
            export_saa_package(
                strategy_path=strat_py,
                card_path=card_yaml,
                passport_path=pp,
                output_dir=tmp_path / "out",
                now_utc=datetime(2026, 12, 23, tzinfo=UTC),
            )

    def test_rejects_missing_schema_version_or_mode(self, tmp_path: Path) -> None:
        strat_py, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fx")
        for missing_key in ("schema_version", "mode"):
            pp_data = _make_valid_passport(
                strat_py, card_yaml, drop_keys=(missing_key,), sign=True
            )
            pp = _write_json(tmp_path / f"pp_no_{missing_key}.json", pp_data)
            with pytest.raises(ValueError, match=missing_key):
                export_saa_package(
                    strategy_path=strat_py,
                    card_path=card_yaml,
                    passport_path=pp,
                    output_dir=tmp_path / f"out_{missing_key}",
                    now_utc=datetime(2026, 12, 23, tzinfo=UTC),
                )

    def test_rejects_missing_preset_in_preset_results_or_missing_passed_or_weights_sha(
        self, tmp_path: Path
    ) -> None:
        strat_py, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fx")

        # Missing preset entry in preset_results
        pp1 = _write_json(
            tmp_path / "pp1.json",
            _make_valid_passport(strat_py, card_yaml, overrides={"preset_results": {}}, sign=True),
        )
        with pytest.raises(ValueError, match="preset_results"):
            export_saa_package(
                strategy_path=strat_py,
                card_path=card_yaml,
                passport_path=pp1,
                output_dir=tmp_path / "o1",
                now_utc=datetime(2026, 12, 23, tzinfo=UTC),
            )

        # Missing 'passed' key in preset_results[preset]
        pp2_data = _make_valid_passport(strat_py, card_yaml, sign=False)
        del pp2_data["preset_results"]["standard_20"]["passed"]
        pp2 = _write_json(tmp_path / "pp2.json", _sign_passport(pp2_data))
        with pytest.raises(ValueError, match="passed"):
            export_saa_package(
                strategy_path=strat_py,
                card_path=card_yaml,
                passport_path=pp2,
                output_dir=tmp_path / "o2",
                now_utc=datetime(2026, 12, 23, tzinfo=UTC),
            )

        # Missing weights_sha256 in preset_results[preset]
        pp3_data = _make_valid_passport(strat_py, card_yaml, sign=False)
        del pp3_data["preset_results"]["standard_20"]["weights_sha256"]
        pp3 = _write_json(tmp_path / "pp3.json", _sign_passport(pp3_data))
        with pytest.raises(ValueError, match="weights_sha256"):
            export_saa_package(
                strategy_path=strat_py,
                card_path=card_yaml,
                passport_path=pp3,
                output_dir=tmp_path / "o3",
                now_utc=datetime(2026, 12, 23, tzinfo=UTC),
            )

    def test_rejects_identity_temporal_and_consistency_contradictions(self, tmp_path: Path) -> None:
        strat_py, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fx")
        now = datetime(2026, 12, 23, tzinfo=UTC)

        bad_cases: list[tuple[str, dict[str, Any], tuple[str, ...]]] = [
            ("wrong_family", {"family_id": "other_family"}, ()),
            ("wrong_track", {"track": "event_pulse"}, ()),
            ("wrong_version", {"version": "9.9.9"}, ()),
            ("nonempty_reasons", {"reasons": ["gate2 failed"]}, ()),
            ("in_rejected", {"rejected_presets": {"standard_20": ["failed"]}}, ()),
            ("missing_issued_at", {}, ("issued_at",)),
            ("future_issued_at", {"issued_at": "2026-12-30T00:00:00+00:00"}, ()),
            (
                "issued_after_expires",
                {
                    "issued_at": "2026-12-23T00:00:00+00:00",
                    "expires_at": "2026-12-22T00:00:00+00:00",
                },
                (),
            ),
            ("zero_trial_count", {"trial_count": 0}, ()),
            ("missing_manifest_commit", {"manifest_commit": None}, ()),
            ("wrong_max_portfolio_weight", {"max_portfolio_weight": 0.99}, ()),
        ]
        for name, overrides, drops in bad_cases:
            pp_data = _make_valid_passport(
                strat_py, card_yaml, overrides=overrides, drop_keys=drops, sign=True
            )
            pp = _write_json(tmp_path / f"pp_{name}.json", pp_data)
            with pytest.raises(ValueError):
                export_saa_package(
                    strategy_path=strat_py,
                    card_path=card_yaml,
                    passport_path=pp,
                    output_dir=tmp_path / f"out_{name}",
                    now_utc=now,
                )

    def test_valid_signed_passport_exports_and_records_passport_sha256(self, tmp_path: Path) -> None:
        strat_py, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fx")
        pp_data = _make_valid_passport(strat_py, card_yaml, sign=True)
        pp = _write_json(tmp_path / "pp_ok.json", pp_data)
        res = export_saa_package(
            strategy_path=strat_py,
            card_path=card_yaml,
            passport_path=pp,
            output_dir=tmp_path / "out_ok",
            now_utc=datetime(2026, 12, 23, tzinfo=UTC),
        )
        ev = json.loads(res.evidence_json_path.read_text(encoding="utf-8"))
        assert ev["admission_status"] == "ADMITTED"
        assert ev["upstream_passport"]["passport_sha256"] == pp_data["passport_sha256"]


class TestStrategyCardParity:
    """BUG-06: StrategyCard.validate() must validate qualified_functions, implementation_form, bool capacity."""

    def test_card_rejects_invalid_qualified_functions_implementation_form_and_bool_capacity(self) -> None:
        card = StrategyCard(
            strategy_id="test_strat_v1",
            track="low_freq",
            rebalance_type="periodic",
            execution_timing="t_close_to_t1_vwap",
            required_data_feeds=("stock_daily",),
            max_portfolio_weight=0.25,
            signal_origin="factor",
            factor_deps=(FactorDependency("f1", "primary"),),
            presets=(PresetSpec(name="base", tranche_divisor=1),),
            qualified_functions=("BOGUS_FUNC",),
            implementation_form="INVALID_FORM",
            max_gross_capacity_cny=True,  # type: ignore[arg-type]
        )
        errs = card.validate()
        assert any("qualified_functions" in e for e in errs)
        assert any("implementation_form" in e for e in errs)
        assert any("max_gross_capacity_cny" in e for e in errs)


class TestWeightValidationAndRiskGuards:
    """BUG-07: Symbol canonicalization, duplicate-after-conversion, illegal symbol, single-stock cap, trading-day check."""

    def test_duplicate_after_symbol_canonicalization_rejected(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2026-01-05", "2026-01-05"],
                "symbol": ["000001.SZ", "sz.000001"],
                "weight": [0.4, 0.4],
            }
        )
        _, errs = validate_target_weights_frame(df)
        assert any("duplicate" in e.lower() for e in errs)

    def test_illegal_symbol_rejected(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2026-01-05"],
                "symbol": ["INVALID_CODE"],
                "weight": [0.5],
            }
        )
        _, errs = validate_target_weights_frame(df)
        assert any("symbol" in e.lower() for e in errs)

    def test_compute_weights_sha256_canonicalizes_symbols(self) -> None:
        df_a = pd.DataFrame({"date": ["2026-01-05"], "symbol": ["000001.SZ"], "weight": [0.5]})
        df_b = pd.DataFrame({"date": ["2026-01-05"], "symbol": ["sz.000001"], "weight": [0.5]})
        assert compute_weights_sha256(df_a) == compute_weights_sha256(df_b)

    def test_single_stock_cap_and_non_trading_day_rejected(self, tmp_path: Path) -> None:
        df = pd.DataFrame(
            {
                "date": ["2026-01-03", "2026-01-05"],  # 2026-01-03 is Saturday
                "symbol": ["000001.SZ", "600519.SH"],
                "weight": [0.20, 0.20],
            }
        )
        _, errs = validate_target_weights_frame(
            df,
            max_single_stock_weight=0.06,
            valid_dates=[pd.Timestamp("2026-01-05")],
        )
        assert any("max_single_stock_weight" in e for e in errs)
        assert any("trading" in e.lower() or "valid_dates" in e.lower() for e in errs)

        with pytest.raises(ValueError, match="max_single_stock_weight"):
            export_target_weights(
                df.iloc[[1]],
                strategy_id="cap_test",
                preset_name="p1",
                output_dir=tmp_path / "w",
                max_single_stock_weight=0.06,
            )


class TestPrimitivesNullIndustry:
    """BUG-08: None/blank industry values must be treated as UNKNOWN, not grouped into literal 'None'."""

    def test_none_industry_not_capped_as_literal_none_group(self) -> None:
        raw = {f"00000{i}.SZ": 0.05 for i in range(1, 7)}  # 6 stocks * 0.05 = 0.30
        ind_map: dict[str, Any] = {sym: None for sym in raw}
        capped = apply_industry_and_single_cap(
            raw,
            ind_map,
            max_single_weight=0.06,
            max_industry_weight=0.20,
            max_total_weight=1.0,
        )
        # Since all industries are missing (None), they should NOT be lumped into a fake "None" industry capped at 0.20
        assert sum(capped.values()) == pytest.approx(0.30, abs=1e-9)


# ---------------------------------------------------------------------------
# Round 1 Red-Team Counterexamples: BUG-09 (qdata legacy PIT leak) &
# BUG-11 (saa_exporter missing/corrupt weights_path + returns_path/sha256)
# ---------------------------------------------------------------------------


def test_bug09_legacy_qdata_pit_filters_ann_date_and_prevents_restatement_leak(
    tmp_path: Path,
) -> None:
    """BUG-09: Legacy Parquet tables with ann_date must filter ann_date <= as_of (no look-ahead)."""
    from strategy_builder.qdata_bridge import load_qdata_table

    qdir = tmp_path / "market_data" / "quarterly" / "fin_roe"
    qdir.mkdir(parents=True)
    fin_df = pd.DataFrame(
        {
            "date": ["2024-12-31", "2024-12-31", "2024-12-31"],
            "symbol": ["000001.SZ", "000001.SZ", "000002.SZ"],
            "ann_date": ["2025-03-15", "2025-04-28", None],
            "roe": [0.12, 0.10, 0.15],
        }
    )
    fin_df.to_parquet(qdir / "2024.parquet", index=False)

    # Before first announcement: 0 rows must be visible
    early = load_qdata_table(tmp_path, "fin_roe", as_of="2025-02-01")
    assert len(early) == 0, f"Leaked unannounced financial rows: {early}"

    # Between original and restatement: only original (0.12) visible, even with column projection
    mid = load_qdata_table(tmp_path, "fin_roe", as_of="2025-03-20", columns=("symbol", "roe"))
    assert len(mid) == 1
    assert float(mid.iloc[0]["roe"]) == 0.12
    assert "ann_date" not in mid.columns  # unrequested PIT helper column trimmed

    # After restatement: both announced rows visible, NaT ann_date still excluded
    late = load_qdata_table(tmp_path, "fin_roe", as_of="2025-05-01")
    assert len(late) == 2


def test_bug11_saa_exporter_rejects_missing_corrupt_weights_path_and_tampered_returns(
    tmp_path: Path,
) -> None:
    """BUG-11: Explicit weights_path missing/corrupt and returns_path traversal/tamper must fail closed."""
    from datetime import datetime

    from strategy_builder.contract import load_strategy_card
    from strategy_builder.saa_exporter import (
        compute_logic_sha256_from_source,
        compute_passport_sha256,
        export_saa_package,
    )

    card_path = tmp_path / "card.yaml"
    card_path.write_text(
        """
strategy_id: rt1_strat_v1
family_id: momentum
track: mid_freq
version: "1.0.0"
hold_days: 5
rebalance_type: periodic
execution_timing: t_close_to_t1_open
signal_semantics: target_portfolio
required_data_feeds: [daily_ohlcv]
max_portfolio_weight: 0.80
max_single_stock_weight: 0.20
max_industry_weight: 0.30
signal_origin: non_factor
presets:
  std:
    top_k: 4
    tranche_divisor: 5
""",
        encoding="utf-8",
    )
    strat_path = tmp_path / "strat.py"
    strat_src = "import pandas as pd\ndef build_weights(ctx):\n    return pd.DataFrame(columns=['date','symbol','weight'])\n"
    strat_path.write_text(strat_src, encoding="utf-8")
    card = load_strategy_card(card_path)
    logic_sha = compute_logic_sha256_from_source(strat_src, card)
    now_dt = datetime(2026, 12, 28, tzinfo=UTC)

    def _write_pp(name: str, preset_res: dict) -> Path:
        pp = {
            "schema_version": "strategy_passport/1.0",
            "mode": "entrypoint",
            "strategy_id": "rt1_strat_v1",
            "family_id": "momentum",
            "track": "mid_freq",
            "version": "1.0.0",
            "verdict": "PASS",
            "reasons": [],
            "approved_presets": ["std"],
            "rejected_presets": {},
            "trial_count": 1,
            "logic_sha256": logic_sha,
            "issued_at": "2026-12-01",
            "expires_at": "2027-06-01",
            "max_portfolio_weight": 0.80,
            "preset_results": {"std": {"preset": "std", "passed": True, **preset_res}},
        }
        pp["passport_sha256"] = compute_passport_sha256(pp)
        out = tmp_path / name
        out.write_text(json.dumps(pp), encoding="utf-8")
        return out

    # 1. Missing weights_path file on disk
    pp_missing = _write_pp("pp_missing.json", {"weights_path": "missing.parquet", "weights_sha256": "a" * 64})
    with pytest.raises(ValueError, match="weights file not found"):
        export_saa_package(
            strategy_path=strat_path,
            card_path=card_path,
            passport_path=pp_missing,
            output_dir=tmp_path / "out_missing",
            preset="std",
            now_utc=now_dt,
        )

    # 2. Corrupt weights_path file on disk -> ValueError (not raw ArrowInvalid)
    (tmp_path / "corrupt.parquet").write_bytes(b"not-a-parquet")
    pp_corrupt = _write_pp("pp_corrupt.json", {"weights_path": "corrupt.parquet", "weights_sha256": "a" * 64})
    with pytest.raises(ValueError, match="unreadable/corrupt weights file"):
        export_saa_package(
            strategy_path=strat_path,
            card_path=card_path,
            passport_path=pp_corrupt,
            output_dir=tmp_path / "out_corrupt",
            preset="std",
            now_utc=now_dt,
        )

    # 3. returns_path traversal
    pp_trav = _write_pp(
        "pp_trav.json",
        {**write_weights_evidence(tmp_path), "returns_path": "../../etc/passwd", "returns_sha256": "b" * 64},
    )
    with pytest.raises(ValueError, match="escapes|relative|absolute"):
        export_saa_package(
            strategy_path=strat_path,
            card_path=card_path,
            passport_path=pp_trav,
            output_dir=tmp_path / "out_trav",
            preset="std",
            now_utc=now_dt,
        )

    # 4. Tampered returns_sha256
    (tmp_path / "returns_std.parquet").write_bytes(b"actual returns")
    pp_tamper = _write_pp(
        "pp_tamper.json",
        {**write_weights_evidence(tmp_path), "returns_path": "returns_std.parquet", "returns_sha256": "b" * 64},
    )
    with pytest.raises(ValueError, match="returns file tampered"):
        export_saa_package(
            strategy_path=strat_path,
            card_path=card_path,
            passport_path=pp_tamper,
            output_dir=tmp_path / "out_tamper",
            preset="std",
            now_utc=now_dt,
        )

"""Industrial-grade hardening tests: qdata pruning/adj_factor, factor_bridge, primitives, eval_bridge, CLI doctor."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from strategy_builder.cli import main as cli_main
from strategy_builder.contract import load_strategy_card
from strategy_builder.eval_bridge import _discover_passport, build_strategy_eval_command
from strategy_builder.factor_bridge import apply_manifest_directions
from strategy_builder.manifest_loader import load_factor_manifest
from strategy_builder.primitives import (
    apply_industry_and_single_cap,
    apply_rank_buffer,
    blend_tranche_slots,
)
from strategy_builder.qdata_bridge import (
    QDataLakeError,
    _prune_partition_files,
    canonicalize_a_share_symbol,
    load_qdata_market_panel,
)
from tests.fixtures import write_synthetic_strategy_fixture

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_partition_pruning_month_quarter_year_and_symbol_norm(tmp_path: Path) -> None:
    monthly = [tmp_path / f"2026_{m:02d}.parquet" for m in range(1, 13)]
    pruned_m = _prune_partition_files(monthly, start_date="2026-08-03", end_date="2026-10-15")
    assert [p.stem for p in pruned_m] == ["2026_08", "2026_09", "2026_10"]

    quarterly = [tmp_path / f"2026_Q{q}.parquet" for q in range(1, 5)]
    pruned_q = _prune_partition_files(quarterly, start_date="2026-07-01", as_of="2026-09-30")
    assert [p.stem for p in pruned_q] == ["2026_Q3"]

    assert canonicalize_a_share_symbol("000001.XSHE") == "000001.SZ"
    assert canonicalize_a_share_symbol("600519.XSHG") == "600519.SH"
    assert canonicalize_a_share_symbol("430047.BJSE") == "430047.BJ"
    assert canonicalize_a_share_symbol("830799") == "830799.BJ"


def test_qdata_bridge_adj_factor_join_and_warmup_and_column_projection(tmp_path: Path) -> None:
    daily_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    adj_dir = tmp_path / "market_data" / "daily" / "adj_factor"
    daily_dir.mkdir(parents=True)
    adj_dir.mkdir(parents=True)

    dates = pd.bdate_range("2026-05-01", periods=50)
    rows = []
    adj_rows = []
    for i, dt in enumerate(dates):
        rows.append(
            {
                "symbol": "000001.SZ",
                "date": dt.strftime("%Y-%m-%d"),
                "open": 10.0,
                "close": 10.0 + i * 0.1,
                "volume": 100000.0,
                "amount": 50_000_000.0,
            }
        )
        adj_rows.append(
            {
                "symbol": "000001.SZ",
                "date": dt.strftime("%Y-%m-%d"),
                "adj_factor": 2.0,
            }
        )
    pd.DataFrame(rows).to_parquet(daily_dir / "2026_05.parquet", index=False)
    pd.DataFrame(adj_rows).to_parquet(adj_dir / "2026_Q2.parquet", index=False)

    panel = load_qdata_market_panel(
        tmp_path,
        start_date="2026-06-01",
        end_date="2026-07-10",
        apply_adj_factor=True,
        warmup_calendar_days=35,
        columns=("open", "close", "volume", "amount"),
    )
    assert not panel.empty
    assert panel["date"].min() >= pd.Timestamp("2026-06-01")
    assert "hfq_close" in panel.columns
    assert float(panel["adj_factor"].iloc[0]) == pytest.approx(2.0)
    assert float(panel["hfq_close"].iloc[0]) == pytest.approx(float(panel["close"].iloc[0]) * 2.0, rel=1e-4)
    # Warmup ensured adv20 is fully populated on first requested day
    assert float(panel["adv20"].iloc[0]) == pytest.approx(50_000_000.0, rel=1e-4)

    with pytest.raises(QDataLakeError):
        load_qdata_market_panel(None, table_name="missing_table")


def test_factor_bridge_direction_locking_and_pit_slicing(tmp_path: Path) -> None:
    _, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fx")
    card = load_strategy_card(card_yaml)
    mf = load_factor_manifest(
        {
            "factor_compute_commit": "ca893e4",
            "generated_at": "2026-12-27T00:00:00Z",
            "schema_version": "factor_manifest/1.0",
            "factor_evaluation_commit": "8f0fbed",
            "factors": {
                "fc_quality_stability_60d": {"route": "MAIN_POOL", "direction": -1, "best_horizon": 20, "gate6_pass": True},
                "fc_crowding_vol_gate_20d": {"route": "GATE_ONLY", "direction": 1, "best_horizon": 20, "gate6_pass": True},
            },
        }
    )
    df = pd.DataFrame(
        [
            {"date": "2026-08-01", "symbol": "000001.SZ", "fc_quality_stability_60d": 2.0, "fc_crowding_vol_gate_20d": 0.1},
            {"date": "2026-08-05", "symbol": "000001.SZ", "fc_quality_stability_60d": 3.0, "fc_crowding_vol_gate_20d": 0.2},
        ]
    )
    res = apply_manifest_directions(df, card=card, manifest=mf, as_of="2026-08-02")
    assert len(res.frame) == 1
    assert res.primary_columns == ("fc_quality_stability_60d__oriented",)
    assert res.gate_columns == ("fc_crowding_vol_gate_20d",)
    assert float(res.frame["fc_quality_stability_60d__oriented"].iloc[0]) == pytest.approx(-2.0)


def test_portfolio_construction_primitives() -> None:
    ranked = [f"S{i:02d}" for i in range(10)]
    picked = apply_rank_buffer(ranked, ["S02", "S08", "S09"], top_k=3, rank_buffer=5, max_replace=1)
    assert "S02" in picked
    assert len(picked) == 3

    raw = {"A": 0.30, "B": 0.30, "C": 0.20, "D": 0.20}
    ind = {"A": "FIN", "B": "FIN", "C": "TECH", "D": "MED"}
    capped = apply_industry_and_single_cap(raw, ind, max_single_weight=0.15, max_industry_weight=0.20)
    assert all(w <= 0.15 + 1e-9 for w in capped.values())
    assert capped["A"] + capped["B"] <= 0.20 + 1e-9

    slots, b1 = blend_tranche_slots([], {"A": 0.5, "B": 0.5}, tranche_divisor=2)
    slots, b2 = blend_tranche_slots(slots, {"B": 0.5, "C": 0.5}, tranche_divisor=2)
    assert len(slots) == 2
    assert b2["A"] == pytest.approx(0.25)
    assert b2["B"] == pytest.approx(0.50)
    assert b2["C"] == pytest.approx(0.25)


def test_eval_bridge_and_cli_doctor_and_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError):
        build_strategy_eval_command(card_path="c.yaml", qdata_root="q")
    with pytest.raises(ValueError):
        build_strategy_eval_command(entrypoint="a:b", card_path="c.yaml")

    pp = tmp_path / "demo_passport.json"
    pp.write_text(json.dumps({"verdict": "PASS", "approved_presets": ["p1"]}), encoding="utf-8")
    found, verdict, presets = _discover_passport(tmp_path)
    assert found == pp
    assert verdict == "PASS"
    assert presets == ("p1",)

    rc_doc = cli_main(["doctor", "--repo-root", str(REPO_ROOT)])
    assert rc_doc == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["healthy"] is True
    assert doc_out["mode"] == "frozen_zero_strategy_infra"
    assert doc_out["zero_strategy_verified"] is True
    assert doc_out["strategies"] == []

    _, val_card = write_synthetic_strategy_fixture(tmp_path / "val_fx", signal_origin="non_factor")
    rc_val = cli_main(["validate", "--card", str(val_card)])
    assert rc_val == 0

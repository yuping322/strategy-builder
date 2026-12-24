"""Unit tests for qdata v3.6 bridge, symbol canonicalization, ZSTD exporter, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from strategy_builder.cli import main as builder_main
from strategy_builder.qdata_bridge import (
    canonicalize_a_share_symbol,
    load_qdata_market_panel,
)
from tests.fixtures import write_synthetic_qdata_lake, write_synthetic_strategy_fixture


def test_symbol_canonicalization_qdata_v36_rules() -> None:
    assert canonicalize_a_share_symbol("sh.600519") == "600519.SH"
    assert canonicalize_a_share_symbol("sz.000001") == "000001.SZ"
    assert canonicalize_a_share_symbol("920001.BJSE") == "920001.BJ"
    assert canonicalize_a_share_symbol("159915") == "159915.SZ"
    assert canonicalize_a_share_symbol("510300") == "510300.SH"
    assert canonicalize_a_share_symbol("830799") == "830799.BJ"


def test_qdata_lake_loading_and_cli_build_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lake = write_synthetic_qdata_lake(tmp_path / "qdata", n_days=120, n_symbols=16)
    panel = load_qdata_market_panel(
        lake, start_date="2023-01-01", end_date="2023-12-31", compact=True
    )
    assert not panel.empty
    assert {"date", "symbol", "close", "adv20", "is_suspended", "industry"}.issubset(panel.columns)

    ext_pkg = tmp_path / "ext_strat_pkg"
    _, card_yaml = write_synthetic_strategy_fixture(
        ext_pkg, strategy_id="demo_build_v1", preset_name="compact_20"
    )
    (ext_pkg / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    out_dir = tmp_path / "weights_out"
    rc = builder_main(
        [
            "build",
            "--entrypoint",
            "ext_strat_pkg.strategy:build_weights",
            "--card",
            str(card_yaml),
            "--qdata-root",
            str(lake),
            "--preset",
            "compact_20",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    pq_path = Path(payload["parquet_path"])
    assert pq_path.is_file()
    schema = pq.read_schema(pq_path)
    assert str(schema.field("date").type) == "date32[day]"
    assert payload["row_count"] > 0

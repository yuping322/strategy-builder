"""Tests for qdata as default source with switchable --market-data fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from strategy_builder.cli import build_parser
from strategy_builder.eval_bridge import build_strategy_eval_command
from strategy_builder.qdata_bridge import resolve_qdata_root


def test_resolve_qdata_root_env_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    d1 = tmp_path / "q1"
    d2 = tmp_path / "q2"
    monkeypatch.delenv("QDATA_ROOT", raising=False)
    monkeypatch.setenv("QDATA_MARKET_DATA_DIR", str(d2))
    assert resolve_qdata_root() == d2

    monkeypatch.setenv("QDATA_ROOT", str(d1))
    assert resolve_qdata_root() == d1


def test_build_and_submit_default_to_qdata_and_allow_market_data_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("QDATA_ROOT", str(tmp_path))
    parser = build_parser()

    args_build = parser.parse_args(["build", "--entrypoint", "pkg.mod:fn", "--card", "card.yaml"])
    assert args_build.qdata_root is None
    assert args_build.market_data is None

    args_fb = parser.parse_args(
        ["build", "--entrypoint", "pkg.mod:fn", "--card", "card.yaml", "--market-data", "flat.parquet"]
    )
    assert args_fb.market_data == "flat.parquet"

    cmd_default = build_strategy_eval_command(entrypoint="pkg.mod:fn", card_path="card.yaml")
    assert "--qdata-root" in cmd_default
    assert str(tmp_path) in cmd_default

    cmd_fb = build_strategy_eval_command(
        entrypoint="pkg.mod:fn", card_path="card.yaml", market_data_path="flat.parquet"
    )
    assert "--market-data" in cmd_fb
    assert "flat.parquet" in cmd_fb

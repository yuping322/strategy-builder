"""Red-team regression tests for qdata v2 snapshot publication, PIT query, flat panel, and doctor."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from strategy_builder._qdata_snapshot import open_snapshot, publication, query_frame
from strategy_builder.cli import main as cli_main
from strategy_builder.cli import run_doctor
from strategy_builder.qdata_bridge import (
    QDataLakeError,
    load_flat_market_panel,
    load_qdata_table,
)


@dataclass
class _FakeTimeSemantics:
    business_time_field: str
    pit_policy: str


@dataclass
class _FakeContract:
    field_names: tuple[str, ...]
    time_semantics: _FakeTimeSemantics


@dataclass
class _FakeWarning:
    code: str


@dataclass
class _FakeCoverage:
    missing_fields: tuple[str, ...] = ()


class _FakeQueryResult:
    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        snapshot_id: str = "snap_001",
        warnings: list[_FakeWarning] | None = None,
        missing_fields: tuple[str, ...] = (),
        error: Exception | None = None,
    ) -> None:
        self._frame = frame
        self.snapshot_id = snapshot_id
        self.warnings = warnings or []
        self.coverage = _FakeCoverage(missing_fields=missing_fields)
        self._error = error

    def raise_for_failure(self) -> None:
        if self._error is not None:
            raise self._error

    def to_pandas(self) -> pd.DataFrame:
        return self._frame.copy()


class _FakeCatalog:
    def __init__(self, datasets: set[str]) -> None:
        self._datasets = datasets

    def snapshot_partitions(self, snapshot_id: str, dataset: str) -> list[dict[str, str]]:
        return [{"dataset": dataset, "snapshot_id": snapshot_id}] if dataset in self._datasets else []


class _FakeClient:
    def __init__(
        self,
        *,
        snapshot_id: str = "snap_001",
        contracts: dict[str, _FakeContract],
        results: dict[str, _FakeQueryResult],
    ) -> None:
        self.resolved_snapshot_id = snapshot_id
        self.contracts = contracts
        self.catalog = _FakeCatalog(set(results))
        self._results = results
        self.recorded_queries: list[dict[str, Any]] = []

    def query(self, req: Any) -> _FakeQueryResult:
        self.recorded_queries.append(dict(req.__dict__))
        return self._results[req.dataset]


def _install_fake_qdata(
    monkeypatch: pytest.MonkeyPatch,
    *,
    version: str = "2.0.0",
    client: Any = None,
) -> None:
    mod = types.ModuleType("qdata")
    mod.__version__ = version  # type: ignore[attr-defined]

    class _FakeDataQuery:
        def __init__(
            self,
            dataset: str,
            *,
            snapshot_id: str,
            columns: tuple[str, ...] = (),
            start: str | None = None,
            end: str | None = None,
            knowledge_time: str | None = None,
        ) -> None:
            self.dataset = dataset
            self.snapshot_id = snapshot_id
            self.columns = columns
            self.start = start
            self.end = end
            self.knowledge_time = knowledge_time

    class _FakeOpened:
        def snapshot(self, sid: str) -> Any:
            return client

    def _open_client(root: Path, *, snapshot: str) -> _FakeOpened:
        return _FakeOpened()

    from qdata.api import publication as _real_pub_mod

    mod.DataQuery = _FakeDataQuery  # type: ignore[attr-defined]
    mod.open_client = _open_client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qdata", mod)
    api_mod = types.ModuleType("qdata.api")
    pub_mod = types.ModuleType("qdata.api.publication")
    pub_mod.publication = _real_pub_mod.publication  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qdata.api", api_mod)
    monkeypatch.setitem(sys.modules, "qdata.api.publication", pub_mod)


def _write_valid_publication(root: Path, sid: str = "snap_001") -> Path:
    snaps = root / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    (snaps / "CURRENT").write_text(f"\ufeff{sid}\n", encoding="utf-8")
    manifest = {
        "snapshot_id": sid,
        "status": "COMMITTED",
        "partitions": [{"dataset": "stock_daily", "partition_value": "2026"}],
    }
    path = snaps / f"{sid}.json"
    path.write_text("\ufeff" + json.dumps(manifest), encoding="utf-8")
    return path


def test_publication_rejects_dotdot_backslash_and_non_dict_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEW-BUG-02: publication() must reject '..', backslashes, non-dict JSON, and handle UTF-8 BOM."""
    monkeypatch.delenv("QDATA_SNAPSHOT_ID", raising=False)
    assert publication(None) is None
    assert publication(tmp_path) is None

    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    for bad_sid in ("..", ".", "a/b", "a\\b", "latest", ""):
        (snaps / "CURRENT").write_text(bad_sid, encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid qdata snapshot id"):
            publication(tmp_path)

    (snaps / "CURRENT").write_text("bad_list", encoding="utf-8")
    (snaps / "bad_list.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid qdata publication"):
        publication(tmp_path)

    valid_path = _write_valid_publication(tmp_path, "snap_ok")
    assert publication(tmp_path) == valid_path
    assert publication(tmp_path / "market_data") == valid_path
    assert publication(tmp_path / "snapshots") == valid_path


def test_open_snapshot_version_guard_and_query_frame_as_of_capping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEW-BUG-01: open_snapshot enforces v2; query_frame caps daily end by as_of and formats ISO dates."""
    pub_path = _write_valid_publication(tmp_path, "snap_001")

    _install_fake_qdata(monkeypatch, version="1.9.0")
    with pytest.raises(RuntimeError, match="Install qdata v2"):
        open_snapshot(pub_path)

    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-23", "2026-12-24"]),
            "symbol": ["000001.SZ", "000001.SZ"],
            "close": [10.0, 11.0],
            "unused_missing": [None, None],
        }
    )
    fin_df = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "report_date": [pd.Timestamp("2026-09-30")],
            "pub_date": [pd.Timestamp("2026-12-24")],
            "operating_revenue": [12.0],
        }
    )
    fake_client = _FakeClient(
        snapshot_id="snap_001",
        contracts={
            "stock_daily": _FakeContract(
                field_names=("date", "symbol", "close"),
                time_semantics=_FakeTimeSemantics(business_time_field="date", pit_policy="none"),
            ),
            "financial_income": _FakeContract(
                field_names=("symbol", "report_date", "pub_date", "operating_revenue"),
                time_semantics=_FakeTimeSemantics(business_time_field="report_date", pit_policy="required"),
            ),
            "broken_tbl": _FakeContract(
                field_names=("date", "symbol"),
                time_semantics=_FakeTimeSemantics(business_time_field="date", pit_policy="none"),
            ),
        },
        results={
            "stock_daily": _FakeQueryResult(daily_df, missing_fields=("unused_missing",)),
            "financial_income": _FakeQueryResult(fin_df),
            "broken_tbl": _FakeQueryResult(
                daily_df, warnings=[_FakeWarning(code="PARTITION_UNREADABLE")]
            ),
        },
    )
    _install_fake_qdata(monkeypatch, version="2.0.0", client=fake_client)
    assert open_snapshot(pub_path) is fake_client

    # Daily query with as_of < end must cap DataQuery.end to as_of (YYYY-MM-DD)
    df_daily = load_qdata_table(
        tmp_path,
        "stock_daily",
        start_date="20261220",
        end_date="2026-12-31",
        as_of=pd.Timestamp("2026-12-24"),
        columns=("close", "nonexistent_col"),
    )
    assert "unused_missing" not in df_daily.columns
    assert fake_client.recorded_queries[-1]["start"] == "2026-12-20"
    assert fake_client.recorded_queries[-1]["end"] == "2026-12-24"
    assert fake_client.recorded_queries[-1]["knowledge_time"] is None

    # PIT financial query formats normalized YYYY-MM-DD knowledge_time
    df_fin = load_qdata_table(tmp_path, "financial_income", as_of="20261224")
    assert df_fin["operating_revenue"].tolist() == [12.0]
    assert fake_client.recorded_queries[-1]["knowledge_time"] == "2026-12-24"

    # PIT financial query without as_of/end fails closed
    with pytest.raises(ValueError, match="requires as_of or end_date"):
        load_qdata_table(tmp_path, "financial_income")

    # Unreadable partition raises RuntimeError
    with pytest.raises(RuntimeError, match="Unreadable qdata partition"):
        load_qdata_table(tmp_path, "broken_tbl")

    # Invalid/traversal dataset names fail closed on v2 path too
    for bad_name in ("", ".", "..", "../stock_daily", "meta/../x", "stock_daily\n"):
        with pytest.raises(QDataLakeError, match="Invalid qdata table_name"):
            load_qdata_table(tmp_path, bad_name)

    # Absent dataset fails closed
    with pytest.raises(QDataLakeError, match="absent from qdata snapshot"):
        load_qdata_table(tmp_path, "missing_ds")

    # query_frame rejects boolean/NaT dates
    with pytest.raises(ValueError, match="Invalid query date"):
        query_frame(fake_client, "stock_daily", as_of=True)
    with pytest.raises(ValueError, match="Invalid/NaT query date"):
        query_frame(fake_client, "stock_daily", as_of=pd.NaT)


def test_doctor_nested_freeze_and_v2_snapshot_and_missing_root_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEW-BUG-04 & NEW-BUG-05: doctor catches nested forbidden dirs, preserves missing-root error, and reports v2 snapshot."""
    repo = tmp_path / "repo"
    (repo / "src" / "strategy_builder").mkdir(parents=True)

    # Nested forbidden dir must fail doctor just like check_infra_redlines
    nested = repo / "src" / "strategy_builder" / "strategies"
    nested.mkdir()
    doc_nested = run_doctor(repo_root=repo)
    assert doc_nested["healthy"] is False
    assert doc_nested["zero_strategy_verified"] is False
    nested.rmdir()

    # Non-existent qdata_root must preserve missing-dir error even if QDATA_SNAPSHOT_ID is set
    monkeypatch.setenv("QDATA_SNAPSHOT_ID", "snap_001")
    missing_root = tmp_path / "does_not_exist"
    doc_missing = run_doctor(repo_root=repo, qdata_root=str(missing_root))
    assert doc_missing["healthy"] is False
    q_info = doc_missing["qdata"]
    assert isinstance(q_info, dict)
    assert "does not exist" in str(q_info.get("error"))

    # Valid v2 publication in doctor
    lake = tmp_path / "lake"
    _write_valid_publication(lake, "snap_001")
    fake_client = _FakeClient(
        snapshot_id="snap_001",
        contracts={},
        results={"stock_daily": _FakeQueryResult(pd.DataFrame())},
    )
    _install_fake_qdata(monkeypatch, version="2.0.0", client=fake_client)
    doc_v2 = run_doctor(repo_root=repo, qdata_root=str(lake))
    assert doc_v2["healthy"] is True
    q_v2 = doc_v2["qdata"]
    assert isinstance(q_v2, dict)
    assert q_v2["snapshot_id"] == "snap_001"
    assert q_v2["stock_daily"] == {"ok": True}
    assert q_v2["etf_hist"] == {"ok": False}

    # Corrupted snapshot manifest triggers healthy=False without uncaught AttributeError
    (lake / "snapshots" / "snap_001.json").write_text("[1, 2]", encoding="utf-8")
    doc_bad = run_doctor(repo_root=repo, qdata_root=str(lake))
    assert doc_bad["healthy"] is False


def test_flat_market_panel_coerces_bool_flags_and_deduplicates_sorted(tmp_path: Path) -> None:
    """NEW-BUG-07: load_flat_market_panel coerces bool flags and sorts/deduplicates (symbol, date)."""
    csv_path = tmp_path / "flat_flags.csv"
    csv_path.write_text(
        "date,symbol,close,is_suspended,is_limit_up\n"
        "2024-01-03,600000,20.0,false,0\n"
        "2024-01-02,000001,10.0,true,1\n"
        "2024-01-02,000001,10.5,false,0\n",
        encoding="utf-8",
    )
    panel = load_flat_market_panel(csv_path)
    assert list(panel["symbol"]) == ["000001.SZ", "600000.SH"]
    assert list(panel["close"]) == [10.5, 20.0]
    assert panel["is_suspended"].dtype == bool
    assert panel["is_limit_up"].dtype == bool
    assert panel["is_suspended"].tolist() == [False, False]


def test_cli_build_handles_runtime_error_from_qdata_v2_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """NEW-BUG-05: CLI build catches RuntimeError (e.g., unreadable qdata v2 partition) and exits with code 2."""
    from tests.fixtures import write_synthetic_strategy_fixture

    _, card_yaml = write_synthetic_strategy_fixture(tmp_path / "fix", strategy_id="rt_build_err")
    lake = tmp_path / "lake"
    _write_valid_publication(lake, "snap_001")
    monkeypatch.delenv("QDATA_SNAPSHOT_ID", raising=False)
    _install_fake_qdata(monkeypatch, version="1.5.0")

    rc = cli_main(
        [
            "build",
            "--entrypoint",
            "tests.fixtures:build_weights",
            "--card",
            str(card_yaml),
            "--qdata-root",
            str(lake),
        ]
    )
    assert rc == 2
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["built"] is False
    assert "Install qdata v2" in err_payload["error"]


def test_r3_normalize_query_date_int_ymd_and_nonlist_partitions_and_eval_bridge_whitespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-BUG-01..03: 8-digit int dates, non-list partitions, and whitespace path args fail closed."""
    from strategy_builder._qdata_snapshot import _normalize_query_date
    from strategy_builder.eval_bridge import build_strategy_eval_command

    assert _normalize_query_date(20261224) == pd.Timestamp("2026-12-24")
    assert _normalize_query_date("20261224") == pd.Timestamp("2026-12-24")

    monkeypatch.delenv("QDATA_SNAPSHOT_ID", raising=False)
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    (snaps / "CURRENT").write_text("bad_part", encoding="utf-8")
    (snaps / "bad_part.json").write_text(
        json.dumps({"snapshot_id": "bad_part", "status": "COMMITTED", "partitions": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid qdata publication"):
        publication(tmp_path)

    with pytest.raises(ValueError, match="Specify exactly one"):
        build_strategy_eval_command(signals_path="   ", card_path="card.yaml", market_data_path="m.parquet")
    with pytest.raises(ValueError, match="card_path must be a non-empty path"):
        build_strategy_eval_command(entrypoint="pkg.m:fn", card_path="   ", market_data_path="m.parquet")
    with pytest.raises(ValueError, match="factor_manifest must be a non-empty path"):
        build_strategy_eval_command(
            entrypoint="pkg.m:fn",
            card_path="card.yaml",
            market_data_path="m.parquet",
            factor_manifest="  ",
        )


def test_r4_bug01_date_normalization_rejects_non_8digit_int_and_float() -> None:
    """R4-BUG-01: np.int64 YYYYMMDD parses properly; non-8-digit int and float fail closed instead of 1970-01-01."""
    import numpy as np

    from strategy_builder._qdata_snapshot import _normalize_query_date
    from strategy_builder.qdata_bridge import _to_naive_timestamp

    assert _normalize_query_date(np.int64(20261224)) == pd.Timestamp("2026-12-24")
    assert _to_naive_timestamp(np.int64(20261224)) == pd.Timestamp("2026-12-24")
    assert _normalize_query_date("2026-12-24T15:00:00Z") == pd.Timestamp("2026-12-24")

    for bad in (202601, 0, -20261224, 20261224.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _normalize_query_date(bad)
        with pytest.raises(ValueError):
            _to_naive_timestamp(bad)  # type: ignore[arg-type]


def test_r4_bug02_duplicate_and_async_entrypoint_rejected() -> None:
    """R4-BUG-02: duplicate or async def build_weights cannot bypass logic_sha256 integrity."""
    from strategy_builder.contract import load_strategy_card
    from strategy_builder.saa_exporter import compute_logic_sha256_from_source

    card = load_strategy_card(
        {
            "strategy_id": "dup_test_strat",
            "track": "low_freq",
            "rebalance_type": "periodic",
            "execution_timing": "t_close_to_t1_vwap",
            "required_data_feeds": ["stock_daily"],
            "max_portfolio_weight": 0.5,
            "signal_origin": "non_factor",
            "presets": [{"name": "p1", "tranche_divisor": 1, "params": {"k": 10}}],
        }
    )
    dup_src = "def build_weights(ctx):\n    return None\n\ndef build_weights(ctx):\n    return 1\n"
    with pytest.raises(ValueError, match="Duplicate entrypoint"):
        compute_logic_sha256_from_source(dup_src, card)

    async_src = "async def build_weights(ctx):\n    return None\n"
    with pytest.raises(ValueError, match="synchronous"):
        compute_logic_sha256_from_source(async_src, card)


def test_r4_bug03_redlines_detect_broken_symlinks_and_nested_docs(tmp_path: Path) -> None:
    """R4-BUG-03: check_docs, check_infra_redlines, and doctor catch broken symlinks & nested forbidden dirs."""
    import importlib.util
    import os

    (tmp_path / "src" / "strategy_builder").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    for rel in (
        "README.md",
        "AGENTS.md",
        "docs/ARCHITECTURE_V2.md",
        "docs/MIGRATION_CHECKLIST_FROM_V1.md",
    ):
        (tmp_path / rel).write_text(
            "strategy-evaluation quant-data-platform short_alpha_admission_extensions",
            encoding="utf-8",
        )
    os.symlink("/nonexistent/strategy_target", tmp_path / "src" / "strategy_builder" / "strategies")

    repo_root = Path(__file__).resolve().parents[1]
    spec_cd = importlib.util.spec_from_file_location("check_docs_r4", repo_root / "scripts" / "check_docs.py")
    assert spec_cd and spec_cd.loader
    mod_cd = importlib.util.module_from_spec(spec_cd)
    spec_cd.loader.exec_module(mod_cd)
    assert any("strategies" in e for e in mod_cd.check_docs(tmp_path))

    spec_cir = importlib.util.spec_from_file_location(
        "check_infra_r4", repo_root / "scripts" / "check_infra_redlines.py"
    )
    assert spec_cir and spec_cir.loader
    mod_cir = importlib.util.module_from_spec(spec_cir)
    spec_cir.loader.exec_module(mod_cir)
    assert any("strategies" in e for e in mod_cir.check_zero_strategy_freeze(tmp_path))

    doc_report = run_doctor(repo_root=tmp_path)
    assert doc_report["healthy"] is False
    assert doc_report["zero_strategy_verified"] is False


def test_r4_bug04_doctor_handles_v2_catalog_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R4-BUG-04: run_doctor catches v2 catalog lookup errors gracefully without crashing."""
    (tmp_path / "src" / "strategy_builder").mkdir(parents=True)
    qroot = tmp_path / "qdata"
    qroot.mkdir()
    fake_manifest = qroot / "snapshots" / "snap_1.json"
    fake_manifest.parent.mkdir()
    fake_manifest.write_text("{}", encoding="utf-8")

    class _ExplodingCatalog:
        def snapshot_partitions(self, sid: str, tbl: str) -> list[str]:
            raise RuntimeError(f"corrupted catalog for {tbl}")

    class _FakeClient:
        resolved_snapshot_id = "snap_1"
        catalog = _ExplodingCatalog()

    monkeypatch.setattr("strategy_builder.cli.publication", lambda _p: fake_manifest)
    monkeypatch.setattr("strategy_builder.cli.open_snapshot", lambda _m: _FakeClient())

    report = run_doctor(repo_root=tmp_path, qdata_root=str(qroot))
    qdata_section = report["qdata"]
    assert isinstance(qdata_section, dict)
    assert qdata_section["stock_daily"]["ok"] is False
    assert "corrupted catalog" in qdata_section["stock_daily"]["error"]


def test_r4_bug05_eval_bridge_rejects_none_and_non_str_args() -> None:
    """R4-BUG-05: build_strategy_eval_command rejects None/non-path args and non-str entrypoint."""
    from strategy_builder.eval_bridge import build_strategy_eval_command

    with pytest.raises(ValueError, match="card_path"):
        build_strategy_eval_command(
            signals_path="s.parquet",
            card_path=None,  # type: ignore[arg-type]
            market_data_path="m.parquet",
        )
    with pytest.raises(ValueError, match="entrypoint"):
        build_strategy_eval_command(
            entrypoint=123,  # type: ignore[arg-type]
            signals_path="s.parquet",
            card_path="c.yaml",
            market_data_path="m.parquet",
        )
    with pytest.raises(ValueError, match="factor_manifest"):
        build_strategy_eval_command(
            signals_path="s.parquet",
            card_path="c.yaml",
            market_data_path="m.parquet",
            factor_manifest=123,  # type: ignore[arg-type]
        )


def test_r4_bug06_exporters_reject_blank_output_dir(tmp_path: Path) -> None:
    """R4-BUG-06: export_target_weights and export_saa_package reject empty/whitespace output_dir."""
    from strategy_builder.saa_exporter import export_saa_package
    from strategy_builder.weight_exporter import export_target_weights

    df = pd.DataFrame({"date": ["2026-01-05"], "symbol": ["000001.SZ"], "weight": [0.5]})
    with pytest.raises(ValueError, match="output_dir"):
        export_target_weights(df, strategy_id="demo_s", preset_name="p1", output_dir="   ")

    with pytest.raises(ValueError, match="output_dir"):
        export_saa_package(
            strategy_path=tmp_path / "s.py",
            card_path=tmp_path / "c.yaml",
            passport_path=tmp_path / "p.json",
            output_dir="   ",
        )


def test_r4_bug07_numpy_float32_non_finite_rejected_and_sanitized() -> None:
    """R4-BUG-07: np.float32('nan')/('inf') are caught in contract params and SAA JSON sanitizer."""
    import numpy as np

    from strategy_builder.contract import _normalize_param_value
    from strategy_builder.saa_exporter import _sanitize_json_value

    with pytest.raises(ValueError, match="non-finite"):
        _normalize_param_value({"x": np.float32("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        _normalize_param_value({"x": np.float32("inf")})

    sanitized = _sanitize_json_value({"a": np.float32("nan"), "b": np.float32(1.5)})
    assert sanitized["a"] is None
    assert sanitized["b"] == pytest.approx(1.5)

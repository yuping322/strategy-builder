"""Disposable development jobs. The lightweight runner only executes fixed test inputs."""

import json
import os
import sys

import pytest

from strategy_builder import isolation
from strategy_builder.cli import main
from strategy_builder.manifest_loader import compute_manifest_sha256
from strategy_builder.workspace import read, write
from tests.fixtures import make_synthetic_market_panel, write_synthetic_factor_manifest

CODE = """import pandas as pd

def build_weights(ctx):
    frame = ctx.market_data.sort_values(["date","symbol"])
    if ctx.as_of is not None:
        frame = frame[frame.date <= ctx.as_of]
    selected = frame.sort_values(["date","close","symbol"]).groupby("date").head(5)
    return selected[["date","symbol"]].assign(weight=0.03)
"""


def response():
    return dict(
        strategy=CODE,
        card=dict(
            strategy_id="test_demo",
            family_id="family",
            version="1.0.0",
            required_data_feeds=["stock_daily"],
            signal_origin="non_factor",
            signal_semantics="entry_cohort",
            hold_days=20,
            max_industry_weight=0.5,
            presets=[dict(name="std", tranche_divisor=1, params={})],
        ),
        proposal=dict(hypothesis="test", risk="test", tests="order"),
    )


@pytest.fixture
def runner(monkeypatch):
    if not os.getenv("SB_NATIVE_TEST"):
        monkeypatch.setattr(
            isolation,
            "command",
            lambda job, args: [
                sys.executable,
                "-I",
                "-B",
                str(isolation.SOURCE / "_worker.py"),
                *args,
            ],
        )


def setup_job(tmp_path, mode="NEW", extra=None):
    w = tmp_path / "workspace"
    task = dict(
        schema_version="strategy_task/1.0",
        mode=mode,
        task_id="t1",
        family_id="family",
        objective="test",
        constraints=dict(max_positions=5, max_gross_weight=0.5, hold_days=20),
    )
    write(tmp_path / "task.json", task)
    answer = response()
    panel = make_synthetic_market_panel(n_days=45, n_symbols=10)
    options = []
    if mode == "REVISE":
        parent = tmp_path / "prior"
        parent.mkdir()
        write(parent / "card.yaml", answer["card"])
        (parent / "strategy.py").write_text(CODE.replace("0.03", "0.04"))
        answer["card"]["version"] = "1.1.0"
        options = ["--parent", str(parent)]
    if mode == "COMPOSE":
        mf = write_synthetic_factor_manifest(tmp_path / "fe.json")
        m = read(mf)
        m["manifest_sha256"] = compute_manifest_sha256(m)
        write(mf, m)
        primary, gate = sorted(m["factors"], reverse=True)
        answer["card"].update(
            signal_origin="factor",
            factor_deps=[
                {"factor_id": primary, "usage": "primary"},
                {"factor_id": gate, "usage": "gate"},
            ],
        )
        answer["strategy"] = CODE.replace('"close"', f'"{primary}__oriented"').replace(
            "selected = frame.", f"selected = frame[frame.{gate} > 0]."
        )
        factors = panel[["date", "symbol"]].copy()
        factors[primary] = panel.close
        factors[gate] = 1.0
        factors.to_parquet(tmp_path / "factors.parquet")
        options = ["--factor-manifest", str(mf), "--factor-data", str(tmp_path / "factors.parquet")]
    panel.to_parquet(tmp_path / "dev.parquet")
    write(tmp_path / "response.json", answer)
    assert (
        cli(
            w,
            "init",
            "--task",
            tmp_path / "task.json",
            "--market-data",
            tmp_path / "dev.parquet",
            *options,
            *(extra or []),
        )
        == 0
    )
    return w


def cli(w, name, *args):
    return main([name, "--workspace", str(w), *map(str, args)])


def put(w, *args):
    return cli(w, "generate", "--model", "unit", "--response", w.parent / "response.json", *args)


def test_workspace_freeze_and_binding(tmp_path, runner, capsys):
    w = setup_job(tmp_path)
    assert cli(w, "context") == cli(w, "catalog", "primitives") == 0
    assert put(w) == cli(w, "inspect") == cli(w, "test") == 0
    assert cli(w, "feedback") == 0
    assert read(w / "feedback.json")["status"] == "DEVELOPED"
    code = w / "candidate/strategy.py"
    code.write_text(CODE.replace("0.03", "0.04"))
    assert cli(w, "freeze") == 2
    code.write_text(CODE)
    capsys.readouterr()
    assert cli(w, "freeze") == 0
    assert json.loads(capsys.readouterr().out)["freeze_id"]
    assert put(w) == 2
    write(w / "context/catalog.json", {})
    assert cli(w, "context") == 2


def test_factor_development(tmp_path, runner):
    w = setup_job(tmp_path, "COMPOSE")
    assert put(w, "--test") == 0
    assert len(read(w / "feedback.json")["probes"]) == 8
    (w / "candidate/strategy.py").write_text(CODE)
    assert cli(w, "run") == 2
    assert "FACTOR_UNPROVEN" in read(w / "feedback.json")["reason"]
    assert cli(w, "freeze") == 2


def test_real_se(tmp_path, runner, capsys):
    pytest.importorskip("strategy_evaluation")
    w = setup_job(tmp_path, "REVISE")
    assert put(w, "--test") == 0
    assert cli(w, "compare") == 0
    assert read(w / "result.json")["parent"]["verdict"] in {"PASS", "REJECT"}
    assert cli(w, "report") == 0
    capsys.readouterr()
    assert cli(w, "freeze") == 0
    fid = json.loads(capsys.readouterr().out)["freeze_id"]
    fresh = make_synthetic_market_panel(n_days=55, n_symbols=10, start_date="2025-01-01")
    fresh.to_parquet(tmp_path / "fresh.parquet")
    opts = ["--validation-data", tmp_path / "fresh.parquet", "--ledger-path", tmp_path / "ledger"]
    assert cli(w, "submit", "--freeze-id", "bad", *opts) == 2
    assert cli(w, "submit", "--freeze-id", fid, *opts) == 0
    assert cli(w, "submit", "--freeze-id", fid) == 0
    assert len((tmp_path / "ledger").read_text().splitlines()) == 1
    assert read(w / "result.json")["scope"] == "owner_review"
    assert (
        cli(
            w,
            "export-saa",
            "--freeze-id",
            fid,
            "--preset",
            "std",
            "--output-dir",
            tmp_path / "denied",
        )
        == 2
    )
    assert (w / "report.md").exists()


def test_provider_loop(tmp_path, runner, monkeypatch):
    from strategy_builder import generation

    monkeypatch.setenv("SB_ENDPOINT", "http://example.invalid/chat")
    monkeypatch.setenv("SB_API_KEY", "test-only")
    with pytest.raises(ValueError, match="HTTPS"):
        generation.request({})
    monkeypatch.setenv("SB_ENDPOINT", "http://localhost:8000/chat")
    requests = []

    class Client:
        status = 200

        def __init__(self, host, port, timeout):
            assert (host, port) == ("localhost", 8000)

        def request(self, verb, path, body, headers):
            assert path == "/chat"
            requests.append(json.loads(body))

        def getresponse(self):
            return self

        def read(self, size):
            data = response()
            if len(requests) == 1:
                data["strategy"] = "import os\n" + CODE
            return json.dumps({"choices": [{"message": {"content": json.dumps(data)}}]}).encode()

        def close(self):
            pass

    monkeypatch.setattr(generation.http.client, "HTTPConnection", Client)
    w = setup_job(tmp_path)
    assert cli(w, "generate", "--model", "unit", "--llm", "--repairs", 1) == 0
    assert len(requests) == 2
    assert "unsupported import" in requests[1]["messages"][1]["content"]
    assert read(w / "feedback.json")["status"] == "DEVELOPED"
    assert "test-only" not in (w / "history/generation/1/request.json").read_text()
    write(tmp_path / "response.json", {"stop": "enough"})
    assert put(w) == 0 and read(w / "feedback.json")["status"] == "STOP"
    assert cli(w, "freeze") == 2
    (tmp_path / "response.json").write_text('{"strategy":1,"strategy":2}')
    assert put(w) == 2
    assert "duplicate" in read(w / "feedback.json")["reason"]
    assert put(w) == put(w) == 2
    assert len(list((w / "history/generation").iterdir())) == 5


def test_portability_and_time(tmp_path):
    import pandas as pd

    from strategy_builder.development import materialize
    from strategy_builder.inputs import normalize

    result = materialize("from strategy_builder.primitives import apply_rank_buffer\n" + CODE)
    assert "def _dedupe_preserve_order" in result and "strategy_builder" not in result
    for prefix in (
        "from .pandas import DataFrame",
        "import socket",
        "x = 1",
        "from strategy_builder.primitives import unknown",
    ):
        with pytest.raises(ValueError):
            materialize(prefix + "\n" + CODE)
    with pytest.raises(ValueError, match="future shift"):
        materialize(CODE.replace("frame.date", "frame.date.shift(periods=-1)"))
    block = pd.DataFrame(
        {"date": ["2025-03-05"], "symbol": ["600000.SH"], "known_at": ["2025-03-05T15:01:00+08:00"]}
    )
    with pytest.raises(ValueError, match="known_at"):
        normalize(block)
    with pytest.raises(ValueError, match="duplicate"):
        normalize(pd.concat([block, block]))


def test_snapshot_factor_loading(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pandas as pd

    from strategy_builder import inputs

    pytest.importorskip("qdata.api.publication")
    folder = tmp_path / "snapshots"
    folder.mkdir()
    write(folder / "pin.json", {"snapshot_id": "pin", "status": "COMMITTED", "partitions": [{}]})
    frame = make_synthetic_market_panel(n_days=10, n_symbols=5)

    def load(*args, **kwargs):
        assert os.environ["QDATA_SNAPSHOT_ID"] == "pin"
        return frame

    def compute(fid, root, **kwargs):
        assert kwargs["snapshot"] == "pin" and kwargs["as_of"] == "2025-03-01"
        return frame.set_index(["date", "symbol"])[["close"]].rename(columns={"close": "probe"})

    monkeypatch.setattr(inputs, "load_qdata_market_panel", load)
    monkeypatch.setitem(
        sys.modules,
        "factor_compute",
        SimpleNamespace(
            CATALOG={"probe": SimpleNamespace(status="active", name="probe")},
            get_factors_from_qdata=compute,
        ),
    )
    monkeypatch.setenv("QDATA_SNAPSHOT_ID", "old")
    actual = inputs.from_lake(tmp_path, "pin", "2024-01-01", "2025-03-01", ["probe"])
    assert os.environ["QDATA_SNAPSHOT_ID"] == "old"
    pd.testing.assert_series_equal(
        actual.probe, actual.groupby("symbol").close.shift(), check_names=False
    )
    with pytest.raises(ValueError, match="pin snapshot"):
        inputs.from_lake(tmp_path, "latest", "2024-01-01", "2025-03-01", [])


def test_isolation_profiles(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "runtime"))
    monkeypatch.setattr(isolation.shutil, "which", lambda name, **kw: "/usr/bin/" + name)
    for platform, fragment in [("linux", "--unshare-all"), ("darwin", "(deny default)")]:
        monkeypatch.setattr(sys, "platform", platform)
        assert fragment in " ".join(isolation.command(tmp_path, ["test"]))
    monkeypatch.setattr(sys, "platform", "unknown")
    with pytest.raises(RuntimeError, match="ISOLATION_UNAVAILABLE"):
        isolation.command(tmp_path, ["test"])


def test_worker_fails_closed(tmp_path, monkeypatch):
    for name, code, exception, match in [
        ("fail", "raise ValueError('error')", RuntimeError, "WORKER_FAILED"),
        ("timeout", "import time; time.sleep(15)", RuntimeError, "WORKER_TIMEOUT"),
        (
            "symlink",
            "import os; os.symlink('dummy','output/test')",
            ValueError,
            "invalid worker artifact",
        ),
    ]:
        job = tmp_path / name
        job.mkdir()
        monkeypatch.setattr(
            isolation, "command", lambda job, args, code=code: [sys.executable, "-I", "-c", code]
        )
        with pytest.raises(exception, match=match):
            isolation.invoke(job, ["test"], timeout=1, prior=b"{}\n")


def test_staged_handover(tmp_path, runner, monkeypatch, capsys):
    """Synthetic SE response exercises the PASS path without minting a real admission."""
    from types import SimpleNamespace

    import pandas as pd

    from strategy_builder import research
    from strategy_builder.contract import compute_weights_sha256
    from strategy_builder.saa_exporter import compute_passport_sha256
    from tests.test_saa_exporter import _write_passport

    w = setup_job(tmp_path)
    answer = response()
    answer["card"]["presets"][0]["name"] = "standard_20"
    write(tmp_path / "response.json", answer)
    assert put(w, "--test") == 0
    original = isolation.invoke

    def fake(job, args, **kwargs):
        if args[0] != "evaluate":
            return original(job, args, **kwargs)
        out = job / "output"
        out.mkdir()
        ppfile = _write_passport(
            out / "test_demo_passport.json",
            strat_path=job / "candidate.py",
            card_path=job / "card.yaml",
            issued_at="2025-01-01T00:00:00+00:00",
        )
        pp = read(ppfile)
        weights = (
            pd.read_parquet(job / "panel.parquet")
            .sort_values(["date", "close", "symbol"])
            .groupby("date")
            .head(5)[["date", "symbol"]]
            .assign(weight=0.03)
        )
        weights.to_parquet(out / "weights.parquet", index=False)
        row = pp["preset_results"]["standard_20"]
        row.update(weights_sha256=compute_weights_sha256(weights), reasons=[])
        pp["reasons"] = []
        pp["passport_sha256"] = compute_passport_sha256(pp)
        write(ppfile, pp)
        record = dict(
            subject_id="test_demo", family_id="family", preset_or_profile="standard_20", meta={}
        )
        (out / "ledger.jsonl").write_bytes(kwargs["prior"] + json.dumps(record).encode() + b"\n")

    monkeypatch.setattr(
        research, "importlib", SimpleNamespace(util=SimpleNamespace(find_spec=lambda name: True))
    )
    monkeypatch.setattr(isolation, "invoke", fake)
    assert cli(w, "diagnose") == 0
    assert not list(w.rglob("*_passport.json"))
    capsys.readouterr()
    assert cli(w, "freeze") == 0
    fid = json.loads(capsys.readouterr().out)["freeze_id"]
    flags = ["--freeze-id", fid]
    (tmp_path / "ledger").write_bytes(b"{}\n")
    assert (
        cli(
            w,
            "submit",
            *flags,
            "--validation-data",
            tmp_path / "dev.parquet",
            "--ledger-path",
            tmp_path / "ledger",
        )
        == 2
    )
    fresh = make_synthetic_market_panel(n_days=55, n_symbols=10, start_date="2025-01-01")
    fresh.to_parquet(tmp_path / "future.parquet")
    assert (
        cli(
            w,
            "submit",
            *flags,
            "--validation-data",
            tmp_path / "future.parquet",
            "--ledger-path",
            tmp_path / "ledger",
        )
        == 0
    )
    assert read(w / "feedback.json")["scope"] == "development"
    assert (
        cli(
            w,
            "parity",
            "--preset",
            "standard_20",
            "--weights",
            w / "evaluation/native/weights.parquet",
        )
        == 0
    )
    pack = tmp_path / "staged"
    assert cli(w, "export-saa", *flags, "--preset", "standard_20", "--output-dir", pack) == 0
    assert len([p for p in pack.rglob("*") if p.is_file()]) == 3
    (w / "evaluation/native/ledger.jsonl").write_bytes(b"")
    assert cli(w, "submit", *flags) == 2


def test_real_factor_se(tmp_path, runner):
    pytest.importorskip("strategy_evaluation")
    w = setup_job(tmp_path, "COMPOSE")
    assert put(w, "--test") == 0
    assert cli(w, "diagnose") == 0
    assert read(w / "result.json")["scope"] == "development"


def test_worker_contract(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pandas as pd

    from strategy_builder import _worker

    w = setup_job(tmp_path, "COMPOSE")
    assert put(w) == 0
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", ["worker", "test"])
    monkeypatch.setattr(_worker.resource, "setrlimit", lambda *args: None)

    def compute(ctx):
        return ctx.market_data[["date", "symbol"]].assign(weight=0.01)

    fake = SimpleNamespace(build_weights=compute)
    monkeypatch.setitem(sys.modules, "candidate", fake)
    (tmp_path / "output").mkdir()
    panel = pd.read_parquet(w / "context/market.parquet")
    panel.to_parquet("panel.parquet")
    # The single-file worker must work without the dataset scanner's thread pools.
    import pyarrow.parquet as pq

    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: pytest.fail("threaded scanner"))
    write(tmp_path / "card.yaml", response()["card"])
    probes = ["base", "full", "prefix", "shuffle", "factor:close", "zero:close"]
    (tmp_path / "probes.json").write_text(json.dumps(probes))
    _worker.main()
    assert len(list((tmp_path / "output").iterdir())) == len(probes)
    fake.build_weights = lambda ctx: None
    with pytest.raises(ValueError, match="DataFrame"):
        _worker.main()


def test_pin_qdata_and_factor_compute(tmp_path):
    import pandas as pd

    pytest.importorskip("factor_compute")
    pytest.importorskip("qdata", minversion="2.0")
    from qdata.ingestion import IngestionService

    service = IngestionService(tmp_path)
    service.register_contracts()
    days = pd.bdate_range("2026-01-01", periods=160)
    keys = dict(symbol=["000001.SZ"] * len(days), date=days)
    close = pd.Series(range(10, 10 + len(days)), dtype=float)
    parts = []
    for name, df in {
        "stock_daily": pd.DataFrame(
            dict(
                **keys,
                open=close,
                high=close + 1,
                low=close - 1,
                close=close,
                amount=100000.0,
                volume=10000.0,
                adjust="none",
            )
        ),
        "adj_factor": pd.DataFrame(dict(**keys, adj_factor=1.0)),
        "trading_calendar": pd.DataFrame(dict(date=days, is_trading_day=True)),
    }.items():
        rec = service.materializer.materialize(name, "2026", df)
        parts.append(
            dict(
                dataset=name, partition_value="2026", version_id=rec["version_id"], path=rec["path"]
            )
        )
    sid = service.catalog.create_snapshot(parts)
    mf = write_synthetic_factor_manifest(tmp_path / "fe.json")
    data = read(mf)
    data["factors"] = {"ma_5": data["factors"]["fc_quality_stability_60d"]}
    data["manifest_sha256"] = compute_manifest_sha256(data)
    write(mf, data)
    task = tmp_path / "compose.json"
    write(
        task,
        dict(
            schema_version="strategy_task/1.0",
            mode="COMPOSE",
            family_id="f",
            task_id="test",
            objective="unit",
        ),
    )
    w = tmp_path / "ws"
    assert (
        cli(
            w,
            "init",
            "--qdata-root",
            tmp_path,
            "--snapshot",
            sid,
            "--start-date",
            "2026-05-01",
            "--end-date",
            str(days[-1].date()),
            "--factor",
            "ma_5",
            "--factor-manifest",
            mf,
            "--task",
            task,
        )
        == 0
    )
    actual = pd.read_parquet(w / "context/market.parquet")
    assert actual.ma_5.iloc[-1] == pytest.approx(close.iloc[-6:-1].mean())


def test_history_truncation_and_exposure(tmp_path, runner):
    w = setup_job(tmp_path)
    answer = response()
    for replacement, reason in [
        ("0.03 if len(frame)>350 else 0.02", "FUTURE_DEPENDENCE"),
        ("0.9", "max_single_stock_weight"),
    ]:
        answer["strategy"] = CODE.replace("0.03", replacement)
        write(tmp_path / "response.json", answer)
        assert put(w, "--test") == 2
        assert reason in read(w / "feedback.json")["reason"]


def test_native_worker_cannot_read_sibling(tmp_path, runner):
    if not os.getenv("SB_NATIVE_TEST"):
        return
    sibling = tmp_path / "owner.txt"
    sibling.write_text("owner")
    job = tmp_path / "job"
    job.mkdir()
    # Deliberately bypass the AST check in this test of the separate OS boundary.
    (job / "candidate.py").write_text(
        "from pathlib import Path\n"
        "try:\n"
        f"    Path({str(sibling)!r}).read_text()\n"
        "except (PermissionError, FileNotFoundError):\n"
        "    raise ValueError('OWNER_INACCESSIBLE')\n"
        "raise ValueError('UNEXPECTED_ACCESS')\n"
    )
    with pytest.raises(RuntimeError, match="OWNER_INACCESSIBLE"):
        isolation.invoke(job, ["test"])

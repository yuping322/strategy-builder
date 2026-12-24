"""Tests for v2.4 zero-strategy freeze, docs gate, AST dependency redlines, and CLI doctor."""

from __future__ import annotations

from pathlib import Path

from scripts.check_docs import check_docs
from scripts.check_infra_redlines import check_zero_strategy_freeze, scan_ast_redlines
from strategy_builder.cli import run_doctor

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_gates_all_clean() -> None:
    assert check_docs(REPO_ROOT) == []
    assert check_zero_strategy_freeze(REPO_ROOT) == []
    assert scan_ast_redlines(REPO_ROOT) == []


def test_ast_redline_catches_forbidden_import_and_hardcoded_path(tmp_path: Path) -> None:
    src_dir = tmp_path / "src" / "strategy_builder"
    src_dir.mkdir(parents=True)
    (src_dir / "bad_mod.py").write_text(
        'import short_alpha_admission\nPATH = "/Users/yuping/secret"\n',
        encoding="utf-8",
    )
    errs = scan_ast_redlines(tmp_path)
    assert any("forbidden cross-repo import" in e for e in errs)
    assert any("hardcoded personal/local path" in e for e in errs)


def test_zero_strategy_freeze_rejects_research_templates_and_strategies(tmp_path: Path) -> None:
    (tmp_path / "src" / "strategy_builder").mkdir(parents=True)
    assert check_zero_strategy_freeze(tmp_path) == []
    assert run_doctor(repo_root=tmp_path)["healthy"] is True

    for forbidden in ("research", "templates", "strategies"):
        d = tmp_path / forbidden
        d.mkdir()
        errs = check_zero_strategy_freeze(tmp_path)
        assert any(forbidden in e for e in errs)
        doc = run_doctor(repo_root=tmp_path)
        assert doc["healthy"] is False
        assert doc["zero_strategy_verified"] is False
        d.rmdir()

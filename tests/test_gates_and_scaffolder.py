"""Tests for check_research_projects, check_research_invariants AST redlines, and scaffold_strategy."""

from __future__ import annotations

from pathlib import Path

from scripts.check_docs import check_docs
from scripts.check_research_invariants import run_causal_smoke_invariants, scan_ast_redlines
from scripts.check_research_projects import check_projects
from scripts.scaffold_strategy import scaffold_strategy

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_gates_all_clean() -> None:
    assert check_docs(REPO_ROOT) == []
    assert check_projects(REPO_ROOT) == []
    assert scan_ast_redlines(REPO_ROOT) == []
    assert run_causal_smoke_invariants(REPO_ROOT) == []


def test_ast_redline_catches_forbidden_import_and_hardcoded_path(tmp_path: Path) -> None:
    bad_dir = tmp_path / "research" / "objective_99_bad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "strategy.py").write_text(
        'import short_alpha_admission\nPATH = "/Users/yuping/secret"\n',
        encoding="utf-8",
    )
    errs = scan_ast_redlines(tmp_path)
    assert any("forbidden cross-repo import" in e for e in errs)
    assert any("hardcoded personal/local path" in e for e in errs)


def test_project_checker_rejects_legacy_backtest_py(tmp_path: Path) -> None:
    target = scaffold_strategy(
        "objective_13_demo",
        strategy_id="demo_v1",
        signal_origin="non_factor",
        base_dir=tmp_path,
    )
    assert check_projects(tmp_path) == []
    (target / "backtest.py").write_text("# forbidden legacy backtest\n", encoding="utf-8")
    errs = check_projects(tmp_path)
    assert any("forbidden legacy file backtest.py" in e for e in errs)

# Migration Checklist: investment-platform v1.2 (2026-09) -> v2.0 (2026-12)

1. Remove or archive `templates/strategy-project/` (Batch 0–6) and `templates/account-skeleton/`.
2. Remove `scripts/scaffold_strategy_project.py` and `scripts/check_template_generation.py`; replace with `scripts/scaffold_strategy.py`.
3. Remove `backtest.py` from all active `research/objective_*/` directories.
4. Archive legacy duplicate demos `research/01_stock_reversal_tplus1/` and `research/06_etf_trend_defense/`.
5. Replace AKShare/Tushare Full-A scraping in `research/real_data/` with `strategy_builder.qdata_bridge`.
6. Upgrade `pyproject.toml` to pin `quant-core==1.0.1` and remove relative `../quant-core/src` pythonpath.
7. Convert each kept `research/objective_*/` to the 5-file v2.0 layout (`README.md`, `card.yaml`, `strategy.py`, `run.py`, `tests/`).
8. Verify CI passes: `ruff`, `check_docs.py`, `check_research_projects.py`, `check_research_invariants.py`, `pytest`, and real `strategy-eval check --entrypoint` E2E.

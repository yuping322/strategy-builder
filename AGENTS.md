# AGENTS.md — strategy-builder v2.1 Rules

1. **Single Responsibility**: This repository builds strategies (`card.yaml` + `build_weights(ctx) -> DataFrame`). Never re-implement cost-adjusted backtesting, sizing, TrialLedger, or paper/live account execution here.
2. **Strict Unidirectional Imports**: Never import `short_alpha_admission`, `factor_evaluation`, or `strategy_evaluation.{gates,execution,ledger,passport}`.
3. **Zero Hardcoded Paths**: Always read `QDATA_ROOT` from CLI args or environment variables.
4. **Hard Card Rules**: `1 <= len(presets) <= 3`, periodic strategies must declare `tranche_divisor >= 1`, `GATE_ONLY` factors cannot have `usage: primary`.
5. **SAA Handover Compliance**: Only strategies with a `PASS` `strategy-evaluation` passport and zero external framework dependencies (verified by `strategy-builder export-saa` AST gate) may be exported into `short-alpha-admission` (`extensions/src/short_alpha_admission_extensions/strategies/` + `docs/evidence/admissions/<strategy_id>.json` + `@register_profile` stub).
6. **Required Checks Before Commit**:
   - `ruff check src research scripts tests`
   - `python scripts/check_docs.py`
   - `python scripts/check_research_projects.py`
   - `python scripts/check_research_invariants.py`
   - `pytest`

# AGENTS.md — strategy-builder v3.0 (External Model Workspaces)

1. **Zero Strategies In-Repo**: Never add strategies, research directories (`research/`), or strategy templates (`templates/`) to `strategy-builder`. Candidates belong in owner-managed workspaces outside SB. Approved handovers target the **SAA extension package** (`extensions/src/short_alpha_admission_extensions/`).
2. **Model boundary**: Only the disposable worker may import generated strategies. Keep the trusted single-file CLI compatible. Preserve fail-closed OS isolation, separate development and owner validation, and require a frozen candidate for formal workspace submission. Use synthetic inputs for tests.
3. **Strict Unidirectional Imports**: Never import `short_alpha_admission`, `short_alpha_admission_extensions`, `factor_evaluation`, or `strategy_evaluation.{gates,execution,ledger,passport}`.
4. **Zero Hardcoded Paths**: Always read `QDATA_ROOT` from CLI args or environment variables.
5. **SAA Extension Handover Compliance**: `strategy-builder` is the multi-factor strategy generator and exporter (non-multi-factor event/rule/microstructure/timing strategies may enter SAA directly if they satisfy the same `strategy-evaluation` `PASS` passport and zero-external-dependency contract). Only strategies exported through `strategy-builder export-saa` with a `PASS` `strategy-evaluation` passport and zero external framework dependencies (verified by AST gate) may be handed over into `short-alpha-admission` (`extensions/src/short_alpha_admission_extensions/strategies/` + `extensions/src/short_alpha_admission_extensions/profiles/` + `docs/evidence/admissions/<strategy_id>.json`).
6. **Required Checks Before Commit**:
   - `ruff check src scripts tests`
   - `mypy src scripts`
   - `python scripts/check_docs.py`
   - `python scripts/check_infra_redlines.py`
   - `pytest --cov=strategy_builder --cov-fail-under=90`
   - `strategy-builder doctor --repo-root .`

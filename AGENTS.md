# AGENTS.md — strategy-builder v2.4.0 (Frozen Zero-Strategy Infrastructure)

1. **Zero Strategies In-Repo**: Never add strategies, research directories (`research/`), or strategy templates (`templates/`) to `strategy-builder`. All new strategies belong in the **SAA extension package** (`extensions/src/short_alpha_admission_extensions/`).
2. **Code Freeze**: `strategy-builder` is frozen as pure factor-to-strategy construction and export infrastructure (`src/strategy_builder/`). Do not add new features or strategy-specific code; only strictly scoped bug/compatibility fixes are permitted.
3. **Strict Unidirectional Imports**: Never import `short_alpha_admission`, `short_alpha_admission_extensions`, `factor_evaluation`, or `strategy_evaluation.{gates,execution,ledger,passport}`.
4. **Zero Hardcoded Paths**: Always read `QDATA_ROOT` from CLI args or environment variables.
5. **SAA Extension Handover Compliance**: `strategy-builder` is the frozen multi-factor strategy generator and exporter (non-multi-factor event/rule/microstructure/timing strategies may enter SAA directly if they satisfy the same `strategy-evaluation` `PASS` passport and zero-external-dependency contract). Only strategies exported through `strategy-builder export-saa` with a `PASS` `strategy-evaluation` passport and zero external framework dependencies (verified by AST gate) may be handed over into `short-alpha-admission` (`extensions/src/short_alpha_admission_extensions/strategies/` + `extensions/src/short_alpha_admission_extensions/profiles/` + `docs/evidence/admissions/<strategy_id>.json`).
6. **Required Checks Before Commit**:
   - `ruff check src scripts tests`
   - `mypy src scripts`
   - `python scripts/check_docs.py`
   - `python scripts/check_infra_redlines.py`
   - `pytest --cov=strategy_builder --cov-fail-under=90`
   - `strategy-builder doctor --repo-root .`

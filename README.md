# strategy-builder (v2.1 — L2a Strategy Construction Layer)

**Status**: `Accepted v2.1` (2026-12-22)  
**Role**: L2a Strategy Construction Workspace (`SC`) bridging `quant-data-platform` (qdata v3.6) + `factor-evaluation` (`factor_manifest/1.0`) → `strategy-evaluation` (v0.3.2) → `short-alpha-admission` (SAA).

## Core Architecture & Hard Boundaries

```text
quant-data-platform (qdata v3.6) + factor-compute + factor-evaluation (admitted_factors_manifest.json)
        │
        ▼
strategy-builder (L2a Strategy Construction: card.yaml + build_weights(ctx) -> weights)
        │  strategy-eval check --entrypoint research.<obj>.strategy:build_weights --card card.yaml
        ▼
strategy-evaluation (v0.3.2: Gate 1-4, TrialLedger, <strategy_id>_passport.json + weights/*.parquet)
        │  strategy-builder export-saa --passport <passport.json> --strategy strategy.py --card card.yaml
        ▼
short-alpha-admission (SAA) / etf-strategy-admission / factor-portfolio-engine (FPE)
```

### Non-Negotiable Redlines
1. **No Duplicate Backtesting / Admission**: Formal cost-adjusted backtesting, sizing, TrialLedger, and admission belong exclusively to `strategy-evaluation`. `backtest.py` and legacy G5 `templates/strategy-project/` are removed.
2. **Strict Unidirectional Dependencies**: Strategy code may depend on `quant-core==1.0.1`, read-only `quant-data-platform` Parquet tables, `factor-compute`, and read-only `admitted_factors_manifest.json`. Importing `short_alpha_admission`, `factor_evaluation`, or `strategy_evaluation.gates` / `execution` is blocked by AST CI gates.
3. **Hard Card Caps**: Every active strategy under `research/objective_*/` follows the 5-file layout (`README.md`, `card.yaml`, `strategy.py`, `run.py`, `tests/`), declares `1 <= len(presets) <= 3`, requires `tranche_divisor >= 1` for periodic rebalances, and forbids `GATE_ONLY` factors from `usage: primary`.
4. **Zero-Dependency SAA Export**: Any strategy exported to `short-alpha-admission` via `strategy-builder export-saa` must hold a `PASS` passport from `strategy-evaluation`, pass the zero-external-dependency AST scan (stdlib + `numpy`/`pandas`/`scipy` only), and ship alongside its schema-1.0 `docs/evidence/admissions/<strategy_id>.json` and `@register_profile` stub.

## Quick Start

```bash
pip install -e ".[dev]"
python scripts/check_docs.py
python scripts/check_research_projects.py
python scripts/check_research_invariants.py
pytest
```

### Submit a Strategy to `strategy-evaluation` v0.3.2

```bash
strategy-builder submit \
  --entrypoint research.objective_04_quality_shareholder_return.strategy:build_weights \
  --card research/objective_04_quality_shareholder_return/card.yaml \
  --qdata-root "$QDATA_ROOT" \
  --factor-manifest path/to/admitted_factors_manifest.json \
  --bundle-dir path/to/live_reference_bundle \
  --ortho-scope incremental
```

### Export a `PASS` Strategy into `short-alpha-admission` (SAA)

```bash
strategy-builder export-saa \
  --strategy research/objective_04_quality_shareholder_return/strategy.py \
  --card research/objective_04_quality_shareholder_return/card.yaml \
  --passport artifacts/strategy_eval/quality_shareholder_return_v2_passport.json \
  --preset standard_20 \
  --output-dir out/saa_handover
```

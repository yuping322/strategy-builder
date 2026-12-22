# Architecture v2.1 — L2a Strategy Construction Layer (`strategy-builder`)

## Upstream Contracts
1. **quant-data-platform (qdata v3.6)**:
   - Partitioned ZSTD Parquet tables under `QDATA_ROOT` (`market_data/{daily,quarterly,meta,event,macro}`).
   - Canonical symbols `<6-digit>.SH/.SZ/.BJ`, `date32[day]` dates, 0 Arrow null columns.
   - Every strategy must declare `required_data_feeds` in `card.yaml` matching `production_feeds_catalog.json`.
2. **factor-compute & factor-evaluation (`factor_manifest/1.0`)**:
   - Read-only JSON manifest (`admitted_factors_manifest.json`), dict-keyed `factors`.
   - `route == "GATE_ONLY"` factors are strictly prohibited from `usage: "primary"`.
   - Locked `direction` (`+1` / `-1`) must be respected.

## Downstream Contracts
3. **strategy-evaluation (v0.3.2)**:
   - Entrypoint: `research.<objective>.strategy:build_weights(ctx: StrategyContext) -> pd.DataFrame`.
   - Output columns: `["date", "symbol", "weight"]`, `weight >= 0`, daily sum `<= 1.0`, 0-seed deterministic, 5-cutoff causal.
   - Formal PASS passport requires `--entrypoint` mode via `strategy-eval check`.
4. **short-alpha-admission (SAA) Compliant Handover (`strategy-builder export-saa`)**:
   - Consumes a `PASS` `<strategy_id>_passport.json`, `card.yaml`, and `strategy.py`.
   - Enforces AST zero-external-dependency gate (Python stdlib + `numpy`/`pandas`/`scipy` only; zero imports of `strategy_builder`, `strategy_evaluation`, `factor_evaluation`, `factor_compute`, `qsearch`, or `short_alpha_admission`).
   - Emits a drop-in 3-file bundle matching SAA repository conventions:
     - `extensions/src/short_alpha_admission_extensions/strategies/<strategy_id>.py`
     - `extensions/src/short_alpha_admission_extensions/profiles/<strategy_id>_profile.py` (`@register_profile`)
     - `docs/evidence/admissions/<strategy_id>.json` (SAA admission evidence schema 1.0)

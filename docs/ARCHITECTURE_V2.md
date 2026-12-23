# Architecture v2.3.1 — L2a Strategy Construction Layer (`strategy-builder`)

## Upstream Contracts
1. **quant-data-platform (qdata v3.6 / v3.7)**:
   - Partitioned ZSTD Parquet tables under `QDATA_ROOT` (`market_data/{daily,quarterly,meta,event,macro}`).
   - Canonical symbols `<6-digit>.SH/.SZ/.BJ`, `date32[day]` dates, 0 Arrow null columns.
   - Every strategy must declare `required_data_feeds` in `card.yaml` matching `production_feeds_catalog.json`.
2. **factor-compute & factor-evaluation (`factor_manifest/1.0` & `1.1`)**:
   - Read-only JSON manifest (`admitted_factors_manifest.json`), dict-keyed `factors` with SHA-256 tamper verification.
   - 5 routes supported: `MAIN_POOL`, `GATE_ONLY`, `ENTRY_OVERLAY`, `REGIME_SCOPED`, `CONDITIONAL_REGIME` (with `target_regimes` and `regime_affinity`).
   - `GATE_ONLY` and `ENTRY_OVERLAY` factors are strictly prohibited from `usage: "primary"`.
   - `MAIN_POOL` (any usage) and any `usage: "primary"` factor require `gate6_pass=True`.
   - Locked `direction` (`+1` / `-1`) is enforced by `factor_bridge.py`.

## Downstream Contracts
3. **strategy-evaluation (v0.3.3 / v0.3.4)**:
   - Entrypoint: `research.<objective>.strategy:build_weights(ctx: StrategyContext) -> pd.DataFrame`.
   - Output columns: `["date", "symbol", "weight"]`, `weight >= 0`, daily sum `<= 1.0`, 0-seed deterministic, 5-cutoff causal.
   - Formal PASS passport requires `--entrypoint` mode via `strategy-eval check`.
   - Supports `benchmark` and `signal_semantics` (`auto`, `target_portfolio`, `entry_cohort`).
4. **short-alpha-admission (SAA) Compliant Handover (`strategy-builder export-saa`)**:
   - Consumes a `PASS` `<strategy_id>_passport.json`, `card.yaml`, and `strategy.py`.
   - Fail-closed checks: requires `verdict == "PASS"`, preset in `approved_presets`, present & matching `logic_sha256`, present & unexpired `expires_at`.
   - Enforces AST zero-external-dependency gate (Python stdlib excluding `importlib` + `numpy`/`pandas`/`scipy` only; blocks dynamic `__import__` and framework imports).
   - Emits a drop-in 3-file bundle matching SAA repository conventions:
     - `extensions/src/short_alpha_admission_extensions/strategies/<strategy_id>.py`
     - `extensions/src/short_alpha_admission_extensions/profiles/<strategy_id>_profile.py` (`@register_profile`)
     - `docs/evidence/admissions/<strategy_id>.json` (SAA admission evidence schema 1.0)

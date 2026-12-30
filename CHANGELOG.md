# Changelog

## v3.0.0

- Added external NEW, REVISE and COMPOSE workspaces, model response import, optional chat generation, bounded repairs and evidence history.
- Added OS-isolated development probes, native SE diagnostics, owner-controlled submission, staged SAA handover and weight comparison.
- Preserved the trusted 2.x CLI and zero-strategy repository policy. The doctor mode string remains compatible with 2.x clients.

## v2.4.0 (2026-12-24) — Frozen Zero-Strategy Infrastructure

- **Zero-Strategy Freeze**: Removed all in-repo research strategies (`research/objective_04_*`, `research/objective_06_*`, `research/objective_11_*`), strategy templates (`templates/`), and strategy scaffolding/batch scripts (`scripts/scaffold_strategy.py`, `scripts/run_colab_hub_task.py`, `scripts/check_research_projects.py`, `scripts/check_research_invariants.py`).
- **SAA Extension Package Handover**: Locked repository scope to pure factor-to-strategy infrastructure (`src/strategy_builder/`) and SAA extension package export (`extensions/src/short_alpha_admission_extensions/`).
- **Automated Freeze Enforcement**: Added `scripts/check_infra_redlines.py`, updated `scripts/check_docs.py` and `strategy-builder doctor` (`mode: "frozen_zero_strategy_infra"`, `zero_strategy_verified: true`) to fail closed if any strategy directory is reintroduced.
- **Includes R38 Hardening**: Retains all 38 rounds of v2.3.1 framework audit fixes across `contract.py`, `manifest_loader.py`, `factor_bridge.py`, `qdata_bridge.py`, `primitives.py`, `weight_exporter.py`, `eval_bridge.py`, `saa_exporter.py`, and `cli.py`.

## v2.2.0 (2026-12-22) — Industrial-Grade Hardening
- **Data Lake (`qdata_bridge.py`)**:
  - Month (`YYYY_MM`), quarter (`YYYY_Q[1-4]`), and year (`YYYY`) partition pruning.
  - Parquet column projection (`columns=`) for low-memory 10-year Full-A scans.
  - Automatic `warmup_calendar_days=45` lookback so rolling `adv20` has zero cold-start distortion.
  - Optional causal join with `daily/adj_factor` attaching `adj_factor`, `hfq_close`, and `hfq_open`.
- **SAA Handover Security (`saa_exporter.py`)**:
  - Strict canonical `CARD+AST` `logic_sha256` parity check matching `strategy-evaluation` v0.3.2 byte-for-byte (blocks post-PASS code/card drift).
  - Strict passport `expires_at` UTC validity gate.
- **Factor & Construction Primitives**:
  - Added `factor_bridge.py` (`apply_manifest_directions`) enforcing manifest-locked `+1/-1` directions and `GATE_ONLY` isolation.
  - Added `primitives.py` (`apply_rank_buffer`, `apply_industry_and_single_cap`, `blend_tranche_slots`).
  - Upgraded `quality_shareholder_return_v2` with `hfq_close`, 20% industry cap, and `tranche_divisor` slot blending.
- **Tooling & CI Governance**:
  - Upgraded `eval_bridge.py` with `timeout_seconds` and structured `EvalRunResult` passport parsing.
  - Aligned `scaffold_strategy.py` and `templates/strategy_template.py` to `top_k=20` (`<=6%` single-stock cap) with rank-buffer defaults.
  - Added `strategy-builder doctor` CLI health check command.
  - Added `mypy src scripts` and `pytest --cov=strategy_builder --cov-fail-under=85` to CI.

## v2.1.0 (2026-12-22)
- Unified package naming to `strategy-builder` and upgraded GitHub Actions to `checkout@v6` + `setup-python@v6`.
- Added `saa_exporter.py` and `strategy-builder export-saa` CLI for zero-dependency SAA handover.

## v2.0.0 (2026-12-22)
- Initial L2a Strategy Construction Layer extraction from legacy `investment-platform`.

## [2.3.0] - 2026-12-22

### Added
- **strategy-evaluation v0.3.3 & factor_manifest/1.1 Alignment**:
  - `contract.py`: Added `signal_semantics` (`auto` / `target_portfolio` / `entry_cohort`), `benchmark`, and `overlay` factor usage.
  - `manifest_loader.py` & `factor_bridge.py`: Added `factor_manifest/1.1` support, `manifest_sha256` tamper verification, `ENTRY_OVERLAY` / `REGIME_SCOPED` routes, and `overlay_columns` isolation.
  - `eval_bridge.py` & `cli.py`: Added `--benchmark` forwarding for `strategy-eval check` and `etf_hist` reporting in `strategy-builder doctor`.
  - `saa_exporter.py`: Upgraded canonical `logic_sha256` to match `strategy-evaluation v0.3.3` (`signal_semantics` included) with backward-compatible `v0.3.2` passport fallback when `signal_semantics == "auto"`.
- **Native ETF / Index Data-Lake Support**:
  - `qdata_bridge.py`: Added `etf_code` and `index_code` column projection & canonicalization and skipped stock `adj_factor` join on non-stock tables (`etf_hist`). Verified on real 2026 Q2–Q4 `etf_hist` Parquet shards with `objective_06_etf_trend_defense`.
- **CI Hardening & Cross-Repo Integration**:
  - Added `.github/workflows/integration.yml` (`workflow_dispatch` + weekly schedule) to run full E2E tests against live `yuping322/strategy-evaluation`.
  - Added comprehensive unit tests for `eval_bridge.py`, `v0.3.3` contract/manifest/hash parity, and `etf_hist` loading, lifting standalone CI coverage cleanly above 90%.


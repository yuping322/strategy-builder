# Changelog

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

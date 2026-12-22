# Objective 04: Quality & Shareholder Return (`quality_shareholder_return_v2`)

- **Track**: `low_freq` (`periodic`, `t_close_to_t1_vwap`)
- **Signal Origin**: `factor` (consumes `MAIN_POOL` stability/quality signal + `GATE_ONLY` crowding volatility pre-gate from `factor-evaluation` `factor_manifest/1.0`)
- **Return Hypothesis**: Mid-to-large-cap liquid A-shares with high trailing risk-adjusted price stability and non-crowded volatility outperform on a 20–30d horizon with low turnover.
- **Evaluation**: Submit via `strategy-eval check --entrypoint research.objective_04_quality_shareholder_return.strategy:build_weights --card research/objective_04_quality_shareholder_return/card.yaml`.

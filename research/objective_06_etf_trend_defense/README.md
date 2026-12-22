# Objective 06: ETF Trend Defense (`etf_trend_defense_v2`)

- **Track**: `low_freq` (`periodic`, `t_close_to_t1_open`)
- **Signal Origin**: `non_factor` (trend-filter + inverse-volatility allocation; holds cash when trend breaks)
- **Return Hypothesis**: Filtering assets above trailing moving average and allocating by inverse trailing volatility dampens left-tail drawdowns orthogonally to pure stock alpha sleeves.
- **Evaluation**: Submit via `strategy-eval check --entrypoint research.objective_06_etf_trend_defense.strategy:build_weights --card research/objective_06_etf_trend_defense/card.yaml --ortho-scope standalone_new_track`.

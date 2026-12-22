# Objective 11: Relative Value Spread Reversion (`ah_relative_value_v2`)

- **Track**: `low_freq` (`periodic`, `t_close_to_t1_vwap`)
- **Signal Origin**: `non_factor` (cross-sectional relative-value dislocation z-score with liquidity & volatility guard)
- **Return Hypothesis**: Liquid names experiencing sharp short-term relative dislocation against their trailing equilibrium revert over 15–20d horizons orthogonally to momentum sleeves.
- **Evaluation**: Submit via `strategy-eval check --entrypoint research.objective_11_ah_relative_value.strategy:build_weights --card research/objective_11_ah_relative_value/card.yaml --ortho-scope incremental`.

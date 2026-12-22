"""Reusable, strictly causal portfolio construction primitives (zero external deps beyond stdlib).

These primitives implement standard L2a construction patterns:
- Rank-buffer hysteresis (`apply_rank_buffer`) to enforce low-frequency turnover caps.
- Exact iterative single-stock and industry weight capping (`apply_industry_and_single_cap`).
- Staggered multi-tranche slot blending (`blend_tranche_slots`) matching `card.tranche_divisor`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def apply_rank_buffer(
    ranked_symbols: Sequence[str],
    incumbents: Sequence[str],
    *,
    top_k: int,
    rank_buffer: int,
    max_replace: int,
) -> list[str]:
    """Select up to `top_k` symbols with causal rank-buffer hysteresis and per-rebalance cap."""
    if top_k <= 0 or not ranked_symbols:
        return []
    rank_map = {sym: idx for idx, sym in enumerate(ranked_symbols)}
    if not incumbents:
        return list(ranked_symbols[:top_k])

    live_incumbents = sorted(
        [s for s in incumbents if s in rank_map],
        key=lambda s: (rank_map[s], s),
    )
    keep_in_buffer = [s for s in live_incumbents if rank_map[s] < rank_buffer]
    drop_candidates = [s for s in live_incumbents if rank_map[s] >= rank_buffer]

    n_replace = min(len(drop_candidates), max(0, max_replace))
    retained = keep_in_buffer + drop_candidates[: len(drop_candidates) - n_replace]
    retained = retained[:top_k]
    retained_set = set(retained)

    needed = max(0, top_k - len(retained))
    additions = [s for s in ranked_symbols if s not in retained_set][:needed]
    return retained + additions


def apply_industry_and_single_cap(
    raw_weights: Mapping[str, float],
    industry_map: Mapping[str, str] | None = None,
    *,
    max_single_weight: float = 0.06,
    max_industry_weight: float = 0.20,
    max_total_weight: float = 1.0,
    iterations: int = 8,
) -> dict[str, float]:
    """Project positive weights to satisfy single-stock, industry, and total weight caps."""
    weights = {str(k): float(v) for k, v in raw_weights.items() if float(v) > 0.0}
    if not weights:
        return {}

    total = sum(weights.values())
    if total > max_total_weight:
        scale = max_total_weight / total
        weights = {k: v * scale for k, v in weights.items()}

    ind_map = industry_map or {}
    for _ in range(iterations):
        changed = False
        # 1. Single-stock cap
        for sym, w in list(weights.items()):
            if w > max_single_weight + 1e-12:
                weights[sym] = max_single_weight
                changed = True

        # 2. Industry cap (only enforce when real industry labels are present)
        ind_sums: dict[str, float] = {}
        for sym, w in weights.items():
            ind = str(ind_map.get(sym, "UNKNOWN"))
            if ind and ind != "UNKNOWN":
                ind_sums[ind] = ind_sums.get(ind, 0.0) + w
        for ind, ind_w in ind_sums.items():
            if ind_w > max_industry_weight + 1e-12:
                ratio = max_industry_weight / ind_w
                for sym in list(weights):
                    if str(ind_map.get(sym, "UNKNOWN")) == ind:
                        weights[sym] *= ratio
                changed = True

        if not changed:
            break

    return {k: v for k, v in sorted(weights.items()) if v > 1e-12}


def blend_tranche_slots(
    slots: list[dict[str, float]],
    new_slot_weights: Mapping[str, float],
    *,
    tranche_divisor: int = 1,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Rotate `tranche_divisor` staggered portfolio slots and return blended weights."""
    divisor = max(1, int(tranche_divisor))
    next_slots = list(slots)
    next_slots.append({str(k): float(v) for k, v in new_slot_weights.items() if float(v) > 0.0})
    if len(next_slots) > divisor:
        next_slots = next_slots[-divisor:]

    blended: dict[str, float] = {}
    inv_n = 1.0 / len(next_slots)
    for slot in next_slots:
        for sym, w in slot.items():
            blended[sym] = blended.get(sym, 0.0) + w * inv_n

    return next_slots, {k: v for k, v in sorted(blended.items()) if v > 1e-12}

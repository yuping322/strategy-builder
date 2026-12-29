"""Reusable, strictly causal portfolio construction primitives (zero external deps beyond stdlib).

These primitives implement standard L2a construction patterns:
- Rank-buffer hysteresis (`apply_rank_buffer`) to enforce low-frequency turnover caps.
- Exact iterative single-stock and industry weight capping (`apply_industry_and_single_cap`).
- Staggered multi-tranche slot blending (`blend_tranche_slots`) matching `card.tranche_divisor`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    if isinstance(items, (str, bytes)):
        raise ValueError(
            f"Expected a sequence of symbols, not bare {type(items).__name__}"
        )
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def apply_rank_buffer(
    ranked_symbols: Sequence[str],
    incumbents: Sequence[str],
    *,
    top_k: int,
    rank_buffer: int,
    max_replace: int,
) -> list[str]:
    """Select up to `top_k` symbols with causal rank-buffer hysteresis and per-rebalance cap."""
    if (
        isinstance(top_k, bool)
        or isinstance(rank_buffer, bool)
        or isinstance(max_replace, bool)
        or not isinstance(top_k, int)
        or not isinstance(rank_buffer, int)
        or not isinstance(max_replace, int)
    ):
        raise ValueError("top_k, rank_buffer, and max_replace must be integers, not bool")
    if isinstance(ranked_symbols, (str, bytes)) or isinstance(incumbents, (str, bytes)):
        raise ValueError("ranked_symbols and incumbents must be sequences of symbols, not bare str/bytes")
    if top_k <= 0 or not ranked_symbols:
        return []
    ranked_unique = _dedupe_preserve_order(ranked_symbols)
    rank_map = {sym: idx for idx, sym in enumerate(ranked_unique)}
    if not incumbents:
        return ranked_unique[:top_k]

    inc_unique = _dedupe_preserve_order(incumbents)
    live_incumbents = sorted(
        [s for s in inc_unique if s in rank_map],
        key=lambda s: (rank_map[s], s),
    )
    keep_in_buffer = [s for s in live_incumbents if rank_map[s] < rank_buffer]
    drop_candidates = [s for s in live_incumbents if rank_map[s] >= rank_buffer]

    n_replace = min(len(drop_candidates), max(0, max_replace))
    retained = keep_in_buffer + drop_candidates[: len(drop_candidates) - n_replace]
    retained = retained[:top_k]
    retained_set = set(retained)

    needed = max(0, top_k - len(retained))
    additions = [s for s in ranked_unique if s not in retained_set][:needed]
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
    """Project positive finite weights to satisfy single-stock, industry, and total weight caps."""
    if (
        isinstance(max_single_weight, bool)
        or isinstance(max_industry_weight, bool)
        or isinstance(max_total_weight, bool)
        or not math.isfinite(max_single_weight)
        or not math.isfinite(max_industry_weight)
        or not math.isfinite(max_total_weight)
        or max_single_weight <= 0.0
        or max_industry_weight <= 0.0
        or max_total_weight <= 0.0
    ):
        return {}
    weights: dict[str, float] = {}
    for k, v in raw_weights.items():
        if isinstance(v, bool):
            continue
        fv = float(v)
        if math.isfinite(fv) and fv > 0.0:
            weights[str(k)] = fv
    if not weights:
        return {}

    total = sum(weights.values())
    if total > max_total_weight:
        scale = max_total_weight / total
        weights = {k: v * scale for k, v in weights.items()}

    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise ValueError("iterations must be an integer, not bool")
    ind_map = industry_map or {}
    for _ in range(max(1, int(iterations))):
        changed = False
        # 1. Single-stock cap
        for sym, w in list(weights.items()):
            if w > max_single_weight + 1e-12:
                weights[sym] = max_single_weight
                changed = True

        # 2. Industry cap (only enforce when real industry labels are present)
        def _norm_ind(raw_ind: object) -> str:
            if raw_ind is None:
                return ""
            s_ind = str(raw_ind).strip()
            return "" if not s_ind or s_ind.upper() in {"UNKNOWN", "NONE", "NAN"} else s_ind

        ind_sums: dict[str, float] = {}
        for sym, w in weights.items():
            ind = _norm_ind(ind_map.get(sym))
            if ind:
                ind_sums[ind] = ind_sums.get(ind, 0.0) + w
        for ind, ind_w in ind_sums.items():
            if ind_w > max_industry_weight + 1e-12:
                ratio = max_industry_weight / ind_w
                for sym in list(weights):
                    if _norm_ind(ind_map.get(sym)) == ind:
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
    if isinstance(tranche_divisor, bool) or not isinstance(tranche_divisor, int):
        raise ValueError("tranche_divisor must be an integer, not bool")
    divisor = max(1, int(tranche_divisor))
    next_slots = list(slots)
    clean_new: dict[str, float] = {}
    for k, v in new_slot_weights.items():
        if isinstance(v, bool):
            continue
        fv = float(v)
        if math.isfinite(fv) and fv > 0.0:
            clean_new[str(k)] = fv
    next_slots.append(clean_new)
    if len(next_slots) > divisor:
        next_slots = next_slots[-divisor:]

    blended: dict[str, float] = {}
    inv_n = 1.0 / len(next_slots)
    for slot in next_slots:
        for sym, w in slot.items():
            if isinstance(w, bool):
                continue
            fw = float(w)
            if math.isfinite(fw) and fw > 0.0:
                blended[sym] = blended.get(sym, 0.0) + fw * inv_n

    return next_slots, {k: v for k, v in sorted(blended.items()) if v > 1e-12}

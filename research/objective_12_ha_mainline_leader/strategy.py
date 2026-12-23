"""ha_mainline_leader_inv_v1 (ha_mainline_follower_revgrowth, sign=-1.0)"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _parse_bool_mask(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0.0).to_numpy(dtype=bool)
    return (
        series.astype("string").str.strip().str.lower()
        .isin({"true", "1", "1.0", "yes", "y", "t"}).fillna(False).to_numpy(dtype=bool)
    )


def _select_with_ind_cap(snap: pd.DataFrame, score_col: str, sign: float, top_k: int, max_ind_weight: float) -> dict[str, float]:
    valid = snap.dropna(subset=[score_col]).copy()
    if valid.empty:
        return {}
    valid["_ord"] = pd.to_numeric(valid[score_col], errors="coerce") * float(sign)
    valid = valid.dropna(subset=["_ord"]).sort_values(["_ord", "symbol"], ascending=[False, True])
    max_per_ind = max(1, int(np.floor(top_k * max_ind_weight + 1e-9)))
    chosen, ind_counts = [], {}
    has_ind = "industry" in valid.columns
    for row in valid.itertuples(index=False):
        sym = str(row.symbol)
        ind = str(getattr(row, "industry", "UNKNOWN")) if has_ind else "UNKNOWN"
        if ind_counts.get(ind, 0) >= max_per_ind:
            continue
        chosen.append(sym)
        ind_counts[ind] = ind_counts.get(ind, 0) + 1
        if len(chosen) >= top_k:
            break
    if not chosen:
        return {}
    w = 1.0 / float(len(chosen))
    return {s: w for s in chosen}


def build_weights(ctx: Any) -> pd.DataFrame:
    cols = set(ctx.market_data.columns)
    if ctx.market_data.empty or not {"date", "symbol"}.issubset(cols) or not ({"close", "hfq_close"} & cols):
        return pd.DataFrame(columns=["date", "symbol", "weight"])

    factor_col = 'ha_mainline_follower_revgrowth'
    sign = -1.0
    keep = [c for c in ("date", "symbol", "close", "hfq_close", "adv20", "is_suspended", "is_st", "industry", factor_col) if c in cols]
    md = ctx.market_data[keep].copy()
    md["date"] = pd.to_datetime(md["date"], errors="coerce").dt.normalize()
    md = md.dropna(subset=["date", "symbol"])
    as_of = getattr(ctx, "as_of", None)
    if as_of is not None:
        md = md[md["date"] <= pd.Timestamp(as_of).normalize()]
    if md.empty:
        return pd.DataFrame(columns=["date", "symbol", "weight"])

    md = md.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")
    if factor_col not in md.columns:
        px = "hfq_close" if "hfq_close" in md.columns else "close"
        md[factor_col] = md.groupby("symbol", sort=False)[px].pct_change(20, fill_method=None)

    top_k = max(1, int(ctx.preset_params.get("top_k", 20)))
    rebal_every = max(1, int(ctx.preset_params.get("rebal_every", 20)))
    tranche_divisor = max(1, int(ctx.preset_params.get("tranche_divisor", 1)))
    step = max(1, rebal_every // tranche_divisor)
    min_adv20 = float(ctx.preset_params.get("min_adv20", 30_000_000.0))
    warmup = max(0, int(ctx.preset_params.get("warmup_days", 35)))
    card = getattr(ctx, "card", None)
    max_ind = float(ctx.preset_params.get("max_industry_weight", getattr(card, "max_industry_weight", 0.40)))

    dates = sorted(md["date"].unique())
    if "adv20" in md.columns:
        md = md[pd.to_numeric(md["adv20"], errors="coerce").fillna(0.0) >= min_adv20]
    if "is_suspended" in md.columns:
        md = md[~_parse_bool_mask(md["is_suspended"])]
    if "is_st" in md.columns:
        md = md[~_parse_bool_mask(md["is_st"])]

    by_date = {dt: grp for dt, grp in md.groupby("date", sort=False)}
    rows: list[dict[str, object]] = []
    tranches: list[dict[str, float]] = [{} for _ in range(tranche_divisor)]
    rebal_count = 0

    for idx, dt in enumerate(dates):
        if idx < warmup:
            continue
        if (idx - warmup) % step == 0 or not any(tranches):
            snap = by_date.get(dt)
            if snap is not None and not snap.empty:
                new_w = _select_with_ind_cap(snap, factor_col, sign=sign, top_k=top_k, max_ind_weight=max_ind)
                if new_w:
                    tranches[rebal_count % tranche_divisor] = new_w
                    rebal_count += 1
        active = [t for t in tranches if t]
        if active:
            inv_n = 1.0 / float(len(active))
            blended: dict[str, float] = {}
            for t in active:
                for sym, w in t.items():
                    blended[sym] = blended.get(sym, 0.0) + w * inv_n
            for sym, w in sorted(blended.items()):
                if w > 0.0:
                    rows.append({"date": dt, "symbol": sym, "weight": w})

    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])

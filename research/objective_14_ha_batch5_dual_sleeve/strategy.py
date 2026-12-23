"""High-Attack Batch 5 Corrected Dual-Sleeve Ensemble (50% Mainline Leader -1 + 50% Inv/AR Report-Date YoY)."""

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


def _select_sleeve(snap: pd.DataFrame, score_col: str, sign: float, top_k: int, max_ind_weight: float) -> dict[str, float]:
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

    f1 = "ha_mainline_follower_revgrowth"
    f2 = "ha_inv_ar_reportdate_yoy"
    keep = [c for c in ("date", "symbol", "close", "hfq_close", "adv20", "is_suspended", "is_st", "industry", f1, f2) if c in cols]
    md = ctx.market_data[keep].copy()
    md["date"] = pd.to_datetime(md["date"], errors="coerce").dt.normalize()
    md = md.dropna(subset=["date", "symbol"])
    as_of = getattr(ctx, "as_of", None)
    if as_of is not None:
        md = md[md["date"] <= pd.Timestamp(as_of).normalize()]
    if md.empty:
        return pd.DataFrame(columns=["date", "symbol", "weight"])

    md = md.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")
    px = "hfq_close" if "hfq_close" in md.columns else "close"
    if f1 not in md.columns:
        md[f1] = md.groupby("symbol", sort=False)[px].pct_change(20, fill_method=None)
    if f2 not in md.columns:
        md[f2] = md.groupby("symbol", sort=False)[px].pct_change(40, fill_method=None)

    top_k = max(1, int(ctx.preset_params.get("top_k", 10)))
    rebal_every = max(1, int(ctx.preset_params.get("rebal_every", 30)))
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
    w1, w2 = {}, {}
    for idx, dt in enumerate(dates):
        if idx < warmup:
            continue
        if (idx - warmup) % rebal_every == 0 or (not w1 and not w2):
            snap = by_date.get(dt)
            if snap is not None and not snap.empty:
                n1 = _select_sleeve(snap, f1, -1.0, top_k=top_k, max_ind_weight=max_ind)
                n2 = _select_sleeve(snap, f2, 1.0, top_k=top_k, max_ind_weight=max_ind)
                if n1:
                    w1 = n1
                if n2:
                    w2 = n2
        combined: dict[str, float] = {}
        if w1 and w2:
            for s, w in w1.items():
                combined[s] = combined.get(s, 0.0) + 0.5 * w
            for s, w in w2.items():
                combined[s] = combined.get(s, 0.0) + 0.5 * w
        elif w1:
            combined = dict(w1)
        elif w2:
            combined = dict(w2)
        for sym, w in sorted(combined.items()):
            if w > 0.0:
                rows.append({"date": dt, "symbol": sym, "weight": w})

    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])

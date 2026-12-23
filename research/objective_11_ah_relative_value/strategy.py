"""Pure causal relative-value dislocation reversion strategy."""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_weights(ctx: Any) -> pd.DataFrame:
    """Rank liquid instruments by negative short-vs-long relative dislocation (causal mean reversion)."""
    if ctx.market_data.empty or not {"date", "symbol", "close"}.issubset(ctx.market_data.columns):
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    keep_cols = [c for c in ("date", "symbol", "close", "adv20", "is_suspended") if c in ctx.market_data.columns]
    md = ctx.market_data[keep_cols].copy()
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")

    top_k = max(1, int(ctx.preset_params.get("top_k", 8)))
    short_w = max(1, int(ctx.preset_params.get("short_window", 5)))
    long_w = max(2, int(ctx.preset_params.get("long_window", 40)))
    rebal_every = max(1, int(ctx.preset_params.get("rebal_every", 15)))
    min_adv20 = float(ctx.preset_params.get("min_adv20", 30_000_000.0))

    grp = md.groupby("symbol", sort=False)["close"]
    md["ma_short"] = grp.transform(lambda s: s.rolling(short_w, min_periods=short_w).mean())
    md["ma_long"] = grp.transform(lambda s: s.rolling(long_w, min_periods=long_w).mean())
    # Higher score = deeper pullback below long equilibrium
    md["rv_score"] = (-(md["ma_short"] / (md["ma_long"] + 1e-9) - 1.0)).replace([float("inf"), float("-inf")], float("nan"))

    dates = sorted(md["date"].unique())
    if "adv20" in md.columns:
        md = md[md["adv20"].fillna(0.0) >= min_adv20]
    if "is_suspended" in md.columns:
        s_susp = md["is_suspended"]
        if pd.api.types.is_bool_dtype(s_susp):
            susp_mask = s_susp.fillna(False).to_numpy(dtype=bool)
        elif pd.api.types.is_numeric_dtype(s_susp):
            susp_mask = s_susp.fillna(0).astype(float).ne(0.0).to_numpy(dtype=bool)
        else:
            susp_mask = (
                s_susp.astype("string")
                .str.strip()
                .str.lower()
                .isin({"true", "1", "1.0", "yes", "y", "t"})
                .fillna(False)
                .to_numpy(dtype=bool)
            )
        md = md[~susp_mask]
    rows: list[dict[str, object]] = []
    last_weights: dict[str, float] = {}

    for idx, dt in enumerate(dates):
        if idx < long_w:
            continue
        if (idx - long_w) % rebal_every == 0 or not last_weights:
            snap = md[md["date"] == dt].dropna(subset=["rv_score"]).sort_values(
                ["rv_score", "symbol"], ascending=[False, True]
            )
            picked = snap.head(top_k)["symbol"].tolist()
            if picked:
                w = 1.0 / len(picked)
                last_weights = {str(sym): w for sym in picked}
        for sym, w in sorted(last_weights.items()):
            rows.append({"date": dt, "symbol": sym, "weight": w})

    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])

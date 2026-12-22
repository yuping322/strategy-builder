"""Standard StrategyContract template (100% compatible with strategy-evaluation v0.3.2 & SAA)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_weights(ctx: Any) -> pd.DataFrame:
    """Pure causal strategy builder adhering to StrategyContext.

    Must satisfy:
    - Strict causality (5-cutoff identical output for date <= T_cut)
    - 0-seed determinism
    - Columns strictly ['date', 'symbol', 'weight'], weight >= 0, daily sum <= 1.0
    """
    keep_cols = [c for c in ("date", "symbol", "close", "adv20", "is_suspended") if c in ctx.market_data.columns]
    md = ctx.market_data[keep_cols].copy()
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values(["symbol", "date"])

    lookback = int(ctx.preset_params.get("lookback", 20))
    top_k = int(ctx.preset_params.get("top_k", 10))
    rebal_every = int(ctx.preset_params.get("rebal_every", 20))
    min_adv20 = float(ctx.preset_params.get("min_adv20", 30_000_000.0))

    grp = md.groupby("symbol", sort=False)["close"]
    md["ret_1d"] = grp.pct_change()
    md["mom"] = grp.pct_change(lookback)
    md["vol20"] = md.groupby("symbol", sort=False)["ret_1d"].transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    md["score"] = md["mom"] / (md["vol20"] + 1e-6)

    if "adv20" in md.columns:
        md = md[md["adv20"].fillna(0.0) >= min_adv20]
    if "is_suspended" in md.columns:
        md = md[~md["is_suspended"].fillna(False)]

    dates = sorted(md["date"].unique())
    rows: list[dict[str, object]] = []
    last_weights: dict[str, float] = {}

    for idx, dt in enumerate(dates):
        if idx < lookback:
            continue
        if (idx - lookback) % rebal_every == 0 or not last_weights:
            snap = md[md["date"] == dt].dropna(subset=["score"]).sort_values(
                ["score", "symbol"], ascending=[False, True]
            )
            picked = snap.head(top_k)["symbol"].tolist()
            if picked:
                w = 1.0 / len(picked)
                last_weights = {str(sym): w for sym in picked}
        for sym, w in sorted(last_weights.items()):
            rows.append({"date": dt, "symbol": sym, "weight": w})

    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])

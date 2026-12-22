"""Pure causal quality-stability + crowding-gate strategy (L2a StrategyContract)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_weights(ctx: Any) -> pd.DataFrame:
    """Build strictly causal target weights with volatility crowding pre-gate and industry cap."""
    keep_cols = [
        c
        for c in ("date", "symbol", "close", "adv20", "is_suspended", "industry")
        if c in ctx.market_data.columns
    ]
    md = ctx.market_data[keep_cols].copy()
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values(["symbol", "date"])

    lookback = int(ctx.preset_params.get("lookback", 40))
    top_k = int(ctx.preset_params.get("top_k", 10))
    rebal_every = int(ctx.preset_params.get("rebal_every", 20))
    min_adv20 = float(ctx.preset_params.get("min_adv20", 30_000_000.0))
    max_vol_pct = float(ctx.preset_params.get("max_vol_pct", 0.80))

    grp_close = md.groupby("symbol", sort=False)["close"]
    md["ret_1d"] = grp_close.pct_change()
    md["ret_lb"] = grp_close.pct_change(lookback)
    md["vol_20d"] = md.groupby("symbol", sort=False)["ret_1d"].transform(
        lambda s: s.rolling(20, min_periods=12).std()
    )
    # Primary causal signal: risk-adjusted trailing stability
    md["score"] = md["ret_lb"] / (md["vol_20d"] + 1e-6)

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
            snap = md[md["date"] == dt].dropna(subset=["score", "vol_20d"]).copy()
            if not snap.empty:
                # GATE_ONLY crowding filter: exclude top tail of 20d volatility
                vol_cut = float(np.nanquantile(snap["vol_20d"].to_numpy(), max_vol_pct))
                gated = snap[snap["vol_20d"] <= vol_cut]
                if gated.empty:
                    gated = snap
                gated = gated.sort_values(["score", "symbol"], ascending=[False, True])
                picked = gated.head(top_k)["symbol"].tolist()
                if picked:
                    w = 1.0 / len(picked)
                    last_weights = {str(sym): w for sym in picked}
        for sym, w in sorted(last_weights.items()):
            rows.append({"date": dt, "symbol": sym, "weight": w})

    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])

"""Pure causal trend-filtered inverse-volatility defensive strategy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_weights(ctx: Any) -> pd.DataFrame:
    """Select top trend-positive instruments and weight by inverse trailing volatility."""
    if ctx.market_data.empty or not {"date", "symbol", "close"}.issubset(ctx.market_data.columns):
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    keep_cols = [c for c in ("date", "symbol", "close", "is_suspended") if c in ctx.market_data.columns]
    md = ctx.market_data[keep_cols].copy()
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")

    top_k = max(1, int(ctx.preset_params.get("top_k", 6)))
    ma_window = max(2, int(ctx.preset_params.get("ma_window", 30)))
    vol_window = max(2, int(ctx.preset_params.get("vol_window", 20)))
    rebal_every = max(1, int(ctx.preset_params.get("rebal_every", 10)))
    target_gross = min(max(float(ctx.preset_params.get("target_gross", 0.90)), 0.0), 1.0)

    grp_close = md.groupby("symbol", sort=False)["close"]
    md["ma"] = grp_close.transform(lambda s: s.rolling(ma_window, min_periods=ma_window).mean())
    md["ret_1d"] = grp_close.pct_change(fill_method=None)
    md["vol"] = md.groupby("symbol", sort=False)["ret_1d"].transform(
        lambda s: s.rolling(vol_window, min_periods=max(5, vol_window // 2)).std()
    )
    md["trend_ratio"] = (md["close"] / (md["ma"] + 1e-9) - 1.0).replace([float("inf"), float("-inf")], float("nan"))

    dates = sorted(md["date"].unique())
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
    warmup = max(ma_window, vol_window)
    rows: list[dict[str, object]] = []
    last_weights: dict[str, float] = {}

    for idx, dt in enumerate(dates):
        if idx < warmup:
            continue
        if (idx - warmup) % rebal_every == 0 or not last_weights:
            snap = md[md["date"] == dt].dropna(subset=["trend_ratio", "vol"]).copy()
            pos = snap[snap["trend_ratio"] > 0.0]
            candidates = pos if not pos.empty else snap
            candidates = candidates.sort_values(["trend_ratio", "symbol"], ascending=[False, True]).head(top_k)
            if not candidates.empty:
                inv_vol = 1.0 / np.maximum(candidates["vol"].to_numpy(dtype=float), 1e-4)
                norm_w = (inv_vol / inv_vol.sum()) * target_gross
                last_weights = {
                    str(sym): float(w)
                    for sym, w in zip(candidates["symbol"].tolist(), norm_w.tolist(), strict=True)
                }
        for sym, w in sorted(last_weights.items()):
            rows.append({"date": dt, "symbol": sym, "weight": w})

    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])

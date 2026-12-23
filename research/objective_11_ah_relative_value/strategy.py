"""Pure causal relative-value dislocation reversion strategy."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def build_weights(ctx: Any) -> pd.DataFrame:
    """Rank liquid instruments by negative short-vs-long relative dislocation (causal mean reversion)."""
    if ctx.market_data.empty or not {"date", "symbol", "close"}.issubset(ctx.market_data.columns):
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    keep_cols = [c for c in ("date", "symbol", "close", "adv20", "is_suspended") if c in ctx.market_data.columns]
    src_md = ctx.market_data.loc[:, ~ctx.market_data.columns.duplicated(keep="last")]
    md = src_md[keep_cols].copy()
    if pd.api.types.is_datetime64_any_dtype(md["date"]):
        dt_s = pd.to_datetime(md["date"], errors="coerce")
        if isinstance(dt_s.dtype, pd.DatetimeTZDtype):
            dt_s = dt_s.dt.tz_localize(None)
        md["date"] = dt_s
    else:
        s_dt = (
            md["date"]
            .astype("string")
            .str.strip()
            .str.replace(r"^(\d{8})\.0$", r"\1", regex=True)
            .str.replace(r"(?:[Zz]|[+-]\d{2}:?\d{2})$", "", regex=True)
        )
        is_ymd8 = s_dt.str.fullmatch(r"\d{8}").fillna(False)
        if bool(is_ymd8.any()):
            out_dt = pd.Series(pd.NaT, index=md.index, dtype="datetime64[ns]")
            out_dt.loc[is_ymd8] = pd.to_datetime(s_dt.loc[is_ymd8], format="%Y%m%d", errors="coerce")
            if bool((~is_ymd8).any()):
                out_dt.loc[~is_ymd8] = pd.to_datetime(
                    s_dt.loc[~is_ymd8], errors="coerce", format="mixed"
                )
            md["date"] = out_dt
        else:
            md["date"] = pd.to_datetime(s_dt, errors="coerce", format="mixed")
    md = md[md["date"].notna() & md["symbol"].notna()].copy()
    if pd.api.types.is_bool_dtype(md["symbol"]):
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    if md["symbol"].dtype == object:
        md = md[~md["symbol"].map(lambda x: isinstance(x, bool))].copy()
    md["symbol"] = md["symbol"].astype(str).str.strip()
    md = md[md["symbol"] != ""]
    md["date"] = md["date"].dt.normalize()
    raw_as_of = getattr(ctx, "as_of", None)
    if raw_as_of is not None and not pd.isna(raw_as_of):
        if isinstance(raw_as_of, int) and not isinstance(raw_as_of, bool) and len(str(raw_as_of)) == 8:
            as_of_ts = pd.to_datetime(str(raw_as_of), format="%Y%m%d", errors="coerce")
        elif isinstance(raw_as_of, str) and raw_as_of.strip().isdigit() and len(raw_as_of.strip()) == 8:
            as_of_ts = pd.to_datetime(raw_as_of.strip(), format="%Y%m%d", errors="coerce")
        else:
            as_of_ts = pd.to_datetime(raw_as_of, errors="coerce")
        if not pd.isna(as_of_ts):
            if as_of_ts.tzinfo is not None:
                as_of_ts = as_of_ts.tz_localize(None)
            md = md[md["date"] <= as_of_ts.normalize()]
    if md.empty:
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    for _ncol in ("close", "hfq_close", "adv20"):
        if _ncol in md.columns:
            if pd.api.types.is_bool_dtype(md[_ncol]):
                md[_ncol] = float("nan")
            elif not pd.api.types.is_numeric_dtype(md[_ncol]):
                _col_s = md[_ncol]
                if _col_s.dtype == object:
                    _col_s = _col_s.where(~_col_s.map(lambda x: isinstance(x, bool)), float("nan"))
                md[_ncol] = pd.to_numeric(_col_s, errors="coerce")
            md[_ncol] = md[_ncol].astype(float).replace([float("inf"), float("-inf")], float("nan"))
            if _ncol in ("close", "hfq_close"):
                md[_ncol] = md[_ncol].where(md[_ncol] > 0.0)
    md = md.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")

    params = getattr(ctx, "preset_params", None) or {}
    def _safe_int(key: str, default: int, floor: int) -> int:
        val = params.get(key)
        if val is None or isinstance(val, bool):
            return max(floor, default)
        try:
            f = float(val)
        except (TypeError, ValueError):
            return max(floor, default)
        return max(floor, int(f)) if math.isfinite(f) else max(floor, default)
    top_k = _safe_int("top_k", 8, 1)
    short_w = _safe_int("short_window", 5, 1)
    long_w = _safe_int("long_window", 40, 2)
    rebal_every = _safe_int("rebal_every", 15, 1)
    def _safe_float(key: str, default: float, lo: float | None = None, hi: float | None = None) -> float:
        val = params.get(key)
        if val is None or isinstance(val, bool):
            return default
        try:
            f = float(val)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(f):
            return default
        if lo is not None and f < lo:
            f = lo
        if hi is not None and f > hi:
            f = hi
        return f
    min_adv20 = _safe_float("min_adv20", 30_000_000.0, lo=0.0)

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

"""Pure causal quality-stability + crowding-gate strategy with rank-buffer, industry cap, and tranche smoothing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def build_weights(ctx: Any) -> pd.DataFrame:
    """Build strictly causal target weights with hfq_close support, rank-buffer, industry cap, and tranche blending."""
    if (
        ctx.market_data.empty
        or not {"date", "symbol"}.issubset(ctx.market_data.columns)
        or not ({"close", "hfq_close"} & set(ctx.market_data.columns))
    ):
        return pd.DataFrame(columns=["date", "symbol", "weight"])
    keep_cols = [
        c
        for c in ("date", "symbol", "close", "hfq_close", "adv20", "is_suspended", "industry")
        if c in ctx.market_data.columns
    ]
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
    lookback = _safe_int("lookback", 40, 1)
    top_k = _safe_int("top_k", 20, 1)
    rebal_every = _safe_int("rebal_every", 30, 1)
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
    max_vol_pct = _safe_float("max_vol_pct", 0.80, lo=0.0, hi=1.0)
    rank_buffer = _safe_int("rank_buffer", max(top_k * 10, 200), 0)
    max_replace = _safe_int("max_replace", max(1, top_k // 4), 0)

    card = getattr(ctx, "card", None)
    raw_mi = float(getattr(card, "max_industry_weight", 0.20)) if card is not None else 0.20
    max_ind = raw_mi if math.isfinite(raw_mi) and raw_mi > 0.0 else 0.20
    tranche_divisor = _safe_int("tranche_divisor", 1, 1)

    price_col = (
        "hfq_close"
        if ("hfq_close" in md.columns and bool(md["hfq_close"].notna().any()))
        else "close"
    )
    grp_px = md.groupby("symbol", sort=False)[price_col]
    md["ret_1d"] = grp_px.pct_change(fill_method=None)
    md["ret_lb"] = grp_px.pct_change(lookback, fill_method=None)
    md["vol_20d"] = md.groupby("symbol", sort=False)["ret_1d"].transform(
        lambda s: s.rolling(20, min_periods=12).std()
    )
    # Primary causal signal: risk-adjusted trailing stability on split-adjusted prices
    md["score"] = (md["ret_lb"] / (md["vol_20d"] + 1e-6)).replace([float("inf"), float("-inf")], float("nan"))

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
    last_slot_weights: dict[str, float] = {}
    tranche_slots: list[dict[str, float]] = []
    blended_weights: dict[str, float] = {}

    for idx, dt in enumerate(dates):
        if idx < lookback:
            continue
        if (idx - lookback) % rebal_every == 0 or not last_slot_weights:
            snap = md[md["date"] == dt].dropna(subset=["score", "vol_20d"]).copy()
            if not snap.empty:
                # GATE_ONLY crowding filter: exclude top tail of 20d volatility
                vol_cut = float(np.nanquantile(snap["vol_20d"].to_numpy(), max_vol_pct))
                gated = snap[snap["vol_20d"] <= vol_cut]
                if gated.empty:
                    gated = snap
                gated = gated.sort_values(["score", "symbol"], ascending=[False, True])
                ranked_syms = [str(s) for s in gated["symbol"].tolist()]
                rank_map = {sym: r for r, sym in enumerate(ranked_syms)}
                ind_map = (
                    dict(zip(gated["symbol"].astype(str), gated["industry"].astype(str), strict=False))
                    if "industry" in gated.columns
                    else {}
                )

                eff_k = min(top_k, max(1, len(ranked_syms) // 2))
                eff_buf = min(rank_buffer, max(eff_k * 2, len(ranked_syms) // 2))
                if not last_slot_weights:
                    picked = ranked_syms[:eff_k]
                else:
                    incumbents = sorted(
                        [s for s in last_slot_weights if s in rank_map],
                        key=lambda s: (rank_map[s], s),
                    )
                    keep_in_buffer = [s for s in incumbents if rank_map[s] < eff_buf]
                    drop_candidates = [s for s in incumbents if rank_map[s] >= eff_buf]
                    n_replace = min(len(drop_candidates), max_replace)
                    retained = keep_in_buffer + drop_candidates[: len(drop_candidates) - n_replace]
                    retained = retained[:eff_k]
                    retained_set = set(retained)
                    needed = max(0, eff_k - len(retained))
                    additions = [s for s in ranked_syms if s not in retained_set][:needed]
                    picked = retained + additions

                if picked:
                    base_w = 1.0 / len(picked)
                    slot_w = {str(sym): base_w for sym in picked}
                    # Enforce industry cap only when universe spans enough real industries to stay invested
                    real_inds = {ind_map.get(s, "UNKNOWN") for s in picked} - {"", "UNKNOWN"}
                    if len(real_inds) * max_ind >= 1.0:
                        for _ in range(6):
                            ind_sums: dict[str, float] = {}
                            for s, w in slot_w.items():
                                ind = ind_map.get(s, "UNKNOWN")
                                if ind and ind != "UNKNOWN":
                                    ind_sums[ind] = ind_sums.get(ind, 0.0) + w
                            over = {i: sw for i, sw in ind_sums.items() if sw > max_ind + 1e-12}
                            if not over:
                                break
                            for ind, sw in over.items():
                                ratio = max_ind / sw
                                for s in list(slot_w):
                                    if ind_map.get(s, "UNKNOWN") == ind:
                                        slot_w[s] *= ratio

                    last_slot_weights = slot_w
                    tranche_slots.append(slot_w)
                    if len(tranche_slots) > tranche_divisor:
                        tranche_slots = tranche_slots[-tranche_divisor:]
                    inv_n = 1.0 / len(tranche_slots)
                    blended: dict[str, float] = {}
                    for sl in tranche_slots:
                        for s, w in sl.items():
                            blended[s] = blended.get(s, 0.0) + w * inv_n
                    blended_weights = {s: w for s, w in sorted(blended.items()) if w > 1e-12}

        for sym, w in sorted(blended_weights.items()):
            rows.append({"date": dt, "symbol": sym, "weight": w})

    return pd.DataFrame(rows, columns=["date", "symbol", "weight"])

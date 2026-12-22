"""Read-only bridge for quant-data-platform (qdata v3.6 / Shared_Quant_Market_Data_FullA)."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

ENV_QDATA_ROOT = "QDATA_ROOT"
LAKE_SUBDIRS = ("", "daily", "quarterly", "meta", "event", "macro")
_SYMBOL_COL_CANDIDATES = ("symbol", "ts_code", "stock_code", "etf_code", "index_code")
_YM_RE = re.compile(r"(19\d{2}|20\d{2})[_-](0[1-9]|1[0-2])\b")
_YQ_RE = re.compile(r"(19\d{2}|20\d{2})[_-]Q([1-4])\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")


class QDataLakeError(FileNotFoundError):
    """Raised when qdata root or required market_data table cannot be located."""


def canonicalize_a_share_symbol(raw: str) -> str:
    """Normalize symbol formats into canonical '<6-digit>.SH/.SZ/.BJ' (aligned with qdata v3.6)."""
    s = str(raw).strip().upper()
    if not s:
        return s
    if s.endswith(".XSHG"):
        return f"{s[:-5]}.SH"
    if s.endswith(".XSHE"):
        return f"{s[:-5]}.SZ"
    if s.endswith(".BJSE"):
        return f"{s[:-5]}.BJ"
    if "." in s:
        left, right = s.split(".", 1)
        if left in {"SH", "SZ", "BJ"} and right.isdigit():
            return f"{right}.{left}"
        return s
    if s.isdigit() and len(s) == 6:
        if s.startswith(("6", "5", "90")):
            return f"{s}.SH"
        if s.startswith(("8", "4", "92")):
            return f"{s}.BJ"
        return f"{s}.SZ"
    return s


def _resolve_table_dir(qdata_root: Path, table_name: str) -> Path:
    candidates: list[Path] = []
    for base in (qdata_root / "market_data", qdata_root):
        for sub in LAKE_SUBDIRS:
            p = (base / sub / table_name) if sub else (base / table_name)
            candidates.append(p)
            candidates.append(p.with_suffix(".parquet"))
    for cand in candidates:
        if cand.exists():
            return cand
    raise QDataLakeError(
        f"qdata table {table_name!r} not found under {qdata_root} "
        f"(checked market_data/{{daily,quarterly,meta,event,macro}}/{table_name})"
    )


def _normalize_date_col(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)
    s_str = series.astype(str).str.strip()
    if len(s_str) > 0 and s_str.iloc[0].isdigit() and len(s_str.iloc[0]) == 8:
        return pd.to_datetime(s_str, format="%Y%m%d", errors="coerce")
    return pd.to_datetime(s_str, errors="coerce")


def _partition_date_bounds(stem: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Return inclusive (start, end) date bounds for YYYY_MM, YYYY_Q[1-4], or YYYY shard names."""
    m_ym = _YM_RE.search(stem)
    if m_ym:
        yr, mo = int(m_ym.group(1)), int(m_ym.group(2))
        start = pd.Timestamp(year=yr, month=mo, day=1)
        end = start + pd.offsets.MonthEnd(0)
        return start, end

    m_yq = _YQ_RE.search(stem)
    if m_yq:
        yr, q = int(m_yq.group(1)), int(m_yq.group(2))
        start_mo = (q - 1) * 3 + 1
        start = pd.Timestamp(year=yr, month=start_mo, day=1)
        end = pd.Timestamp(year=yr, month=start_mo + 2, day=1) + pd.offsets.MonthEnd(0)
        return start, end

    m_y = _YEAR_RE.search(stem)
    if m_y:
        yr = int(m_y.group(1))
        return pd.Timestamp(year=yr, month=1, day=1), pd.Timestamp(year=yr, month=12, day=31)

    return None


def _prune_partition_files(
    files: list[Path],
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> list[Path]:
    """Prune Parquet partition files at month/quarter/year granularity."""
    min_dt = pd.Timestamp(start_date) if start_date is not None else None
    max_dt = pd.Timestamp(end_date) if end_date is not None else None
    if as_of is not None:
        as_of_dt = pd.Timestamp(as_of)
        max_dt = as_of_dt if max_dt is None else min(max_dt, as_of_dt)
    if min_dt is None and max_dt is None:
        return files

    kept: list[Path] = []
    for f in files:
        bounds = _partition_date_bounds(f.stem)
        if bounds is None:
            kept.append(f)
            continue
        p_start, p_end = bounds
        if min_dt is not None and p_end < min_dt:
            continue
        if max_dt is not None and p_start > max_dt:
            continue
        kept.append(f)
    return kept or files


def _read_parquet_projected(path: Path, columns: Sequence[str] | None) -> pd.DataFrame:
    if not columns:
        return pd.read_parquet(path)
    import pyarrow.parquet as pq

    avail = set(pq.read_schema(path).names)
    req = [c for c in columns if c in avail]
    return pd.read_parquet(path, columns=req or None)


def load_qdata_table(
    qdata_root: str | Path | None,
    table_name: str,
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    as_of: str | pd.Timestamp | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load a partitioned ZSTD Parquet table from qdata v3.6 with partition/column pruning and strict PIT."""
    resolved = qdata_root or os.environ.get(ENV_QDATA_ROOT)
    if not resolved:
        raise QDataLakeError(f"qdata root not specified; pass --qdata-root or set {ENV_QDATA_ROOT}")
    root = Path(resolved)
    target = _resolve_table_dir(root, table_name)

    proj_cols: list[str] | None = None
    if columns is not None:
        proj_cols = list(
            dict.fromkeys(
                [*columns, *_SYMBOL_COL_CANDIDATES, "date", "trade_date"]
            )
        )

    if target.is_file():
        df = _read_parquet_projected(target, proj_cols)
    else:
        all_files = sorted(target.glob("*.parquet"))
        if not all_files:
            raise QDataLakeError(f"No .parquet partitions found in {target}")
        files = _prune_partition_files(
            all_files, start_date=start_date, end_date=end_date, as_of=as_of
        )
        df = pd.concat([_read_parquet_projected(f, proj_cols) for f in files], ignore_index=True)

    for col in _SYMBOL_COL_CANDIDATES:
        if col in df.columns:
            df["symbol"] = df[col].map(canonicalize_a_share_symbol)
            break

    for dcol in ("date", "trade_date"):
        if dcol in df.columns:
            df["date"] = _normalize_date_col(df[dcol])
            break

    if "date" in df.columns:
        if start_date is not None:
            df = df[df["date"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        if as_of is not None:
            df = df[df["date"] <= pd.Timestamp(as_of)]

    return df.reset_index(drop=True)


def load_qdata_market_panel(
    qdata_root: str | Path | None,
    *,
    table_name: str = "stock_daily",
    start_date: str | None = None,
    end_date: str | None = None,
    as_of: str | pd.Timestamp | None = None,
    compact: bool = True,
    apply_adj_factor: bool = True,
    warmup_calendar_days: int = 45,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load standardized market panel (stock_daily / etf_hist / index_daily) aligned with strategy-evaluation v0.3.3.

    Supports:
    - Month/quarter/year Parquet partition pruning + optional column projection.
    - Automatic `warmup_calendar_days` lookback before `start_date` so rolling `adv20`
      has no cold-start distortion at the start of the requested window.
    - Optional causal join with `daily/adj_factor` (for `stock_daily`) to attach
      `adj_factor`, `hfq_close`, and `hfq_open` without modifying raw unadjusted prices.
    """
    fetch_start: pd.Timestamp | None = None
    if start_date is not None:
        req_start = pd.Timestamp(start_date)
        fetch_start = (
            req_start - pd.Timedelta(days=warmup_calendar_days)
            if warmup_calendar_days > 0
            else req_start
        )

    df = load_qdata_table(
        qdata_root,
        table_name,
        start_date=fetch_start,
        end_date=end_date,
        as_of=as_of,
        columns=columns,
    )
    if df.empty:
        return df

    if "open" not in df.columns and "close" in df.columns:
        df["open"] = df["close"]
    if "vwap" not in df.columns and "close" in df.columns:
        df["vwap"] = df["close"]
    if "amount" not in df.columns:
        df["amount"] = 0.0
    if "is_suspended" not in df.columns:
        vol_zero = df["volume"].fillna(0.0) <= 0.0 if "volume" in df.columns else False
        amt_zero = df["amount"].fillna(0.0) <= 0.0
        df["is_suspended"] = vol_zero & amt_zero
    if "is_limit_up" not in df.columns:
        df["is_limit_up"] = False
    if "is_limit_down" not in df.columns:
        df["is_limit_down"] = False
    if "industry" not in df.columns:
        df["industry"] = "ETF" if "etf" in table_name.lower() else "UNKNOWN"

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Optional causal join of daily/adj_factor for stock_daily split/dividend-adjusted analytics
    if apply_adj_factor and "adj_factor" not in df.columns:
        if table_name == "stock_daily":
            try:
                adj = load_qdata_table(
                    qdata_root,
                    "adj_factor",
                    start_date=fetch_start,
                    end_date=end_date,
                    as_of=as_of,
                    columns=("symbol", "date", "adj_factor"),
                )
            except QDataLakeError:
                adj = pd.DataFrame()
            if not adj.empty and "adj_factor" in adj.columns:
                adj = adj.drop_duplicates(subset=["symbol", "date"], keep="last")
                df = df.merge(
                    adj[["symbol", "date", "adj_factor"]], on=["symbol", "date"], how="left"
                )
                df["adj_factor"] = (
                    df.groupby("symbol", sort=False)["adj_factor"].ffill().fillna(1.0)
                )
            else:
                df["adj_factor"] = 1.0
        else:
            df["adj_factor"] = 1.0

    if "adj_factor" in df.columns and "close" in df.columns:
        df["hfq_close"] = df["close"].astype(np.float64) * df["adj_factor"].astype(np.float64)
        if "open" in df.columns:
            df["hfq_open"] = df["open"].astype(np.float64) * df["adj_factor"].astype(np.float64)

    if "adv20" not in df.columns:
        df["adv20"] = (
            df.groupby("symbol", sort=False)["amount"]
            .transform(lambda s: s.rolling(20, min_periods=5).mean())
            .fillna(0.0)
        )

    # Trim warmup rows back to exact requested start_date
    if start_date is not None:
        df = df[df["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)

    if compact:
        for col in (
            "open",
            "high",
            "low",
            "close",
            "vwap",
            "volume",
            "amount",
            "adv20",
            "adj_factor",
            "hfq_close",
            "hfq_open",
        ):
            if col in df.columns and pd.api.types.is_float_dtype(df[col]):
                df[col] = df[col].astype(np.float32)

    return df

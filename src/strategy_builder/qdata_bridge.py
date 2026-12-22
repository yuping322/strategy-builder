"""Read-only bridge for quant-data-platform (qdata v3.6 / Shared_Quant_Market_Data_FullA)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ENV_QDATA_ROOT = "QDATA_ROOT"
LAKE_SUBDIRS = ("", "daily", "quarterly", "meta", "event", "macro")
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


def _prune_partition_files(
    files: list[Path],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> list[Path]:
    min_yr = pd.Timestamp(start_date).year if start_date is not None else None
    max_yr: int | None = pd.Timestamp(end_date).year if end_date is not None else None
    if as_of is not None:
        as_of_yr = pd.Timestamp(as_of).year
        max_yr = as_of_yr if max_yr is None else min(max_yr, as_of_yr)
    if min_yr is None and max_yr is None:
        return files

    kept: list[Path] = []
    for f in files:
        m = _YEAR_RE.search(f.stem)
        if m is None:
            kept.append(f)
            continue
        f_yr = int(m.group(1))
        if min_yr is not None and f_yr < min_yr:
            continue
        if max_yr is not None and f_yr > max_yr:
            continue
        kept.append(f)
    return kept or files


def load_qdata_table(
    qdata_root: str | Path | None,
    table_name: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load a partitioned ZSTD Parquet table from qdata v3.6 with partition pruning and strict PIT."""
    resolved = qdata_root or os.environ.get(ENV_QDATA_ROOT)
    if not resolved:
        raise QDataLakeError(f"qdata root not specified; pass --qdata-root or set {ENV_QDATA_ROOT}")
    root = Path(resolved)
    target = _resolve_table_dir(root, table_name)

    if target.is_file():
        df = pd.read_parquet(target)
    else:
        all_files = sorted(target.glob("*.parquet"))
        if not all_files:
            raise QDataLakeError(f"No .parquet partitions found in {target}")
        files = _prune_partition_files(
            all_files, start_date=start_date, end_date=end_date, as_of=as_of
        )
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    for col in ("symbol", "ts_code", "stock_code"):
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
) -> pd.DataFrame:
    """Load standardized market panel aligned with strategy-evaluation v0.3.2."""
    df = load_qdata_table(
        qdata_root,
        table_name,
        start_date=start_date,
        end_date=end_date,
        as_of=as_of,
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
        df["industry"] = "UNKNOWN"

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    if "adv20" not in df.columns:
        df["adv20"] = (
            df.groupby("symbol", sort=False)["amount"]
            .transform(lambda s: s.rolling(20, min_periods=5).mean())
            .fillna(0.0)
        )

    if compact:
        for col in ("open", "high", "low", "close", "vwap", "volume", "amount", "adv20", "adj_factor"):
            if col in df.columns and pd.api.types.is_float_dtype(df[col]):
                df[col] = df[col].astype(np.float32)

    return df

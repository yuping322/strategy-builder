"""Read-only bridge for quant-data-platform (qdata v2 or legacy Parquet / Shared_Quant_Market_Data_FullA)."""

from __future__ import annotations

import numbers
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._qdata_snapshot import open_snapshot, publication, query_frame
from .contract import _normalize_weights_date_col as _normalize_date_col

ENV_QDATA_ROOT = "QDATA_ROOT"
ENV_QDATA_MARKET_DATA_DIR = "QDATA_MARKET_DATA_DIR"


def resolve_qdata_root(qdata_root: str | Path | None = None) -> Path | None:
    """Resolve qdata root from explicit path, QDATA_ROOT, or QDATA_MARKET_DATA_DIR."""
    if qdata_root is not None:
        if not isinstance(qdata_root, (str, Path)):
            raise QDataLakeError(f"Invalid qdata_root={qdata_root!r}; expected str or Path")
        raw = str(qdata_root).strip()
        return Path(raw) if raw else None
    for env_key in (ENV_QDATA_ROOT, ENV_QDATA_MARKET_DATA_DIR):
        env_val = os.environ.get(env_key)
        if env_val and env_val.strip():
            return Path(env_val.strip())
    return None
LAKE_SUBDIRS = ("", "daily", "quarterly", "meta", "event", "macro")
_SYMBOL_COL_CANDIDATES = ("symbol", "ts_code", "stock_code", "etf_code", "index_code")
_YM_RE = re.compile(r"(?:^|[^0-9])(19\d{2}|20\d{2})[_-](0[1-9]|1[0-2])(?:[^0-9]|$)")
_YQ_RE = re.compile(r"(?:^|[^0-9])(19\d{2}|20\d{2})[_-]Q([1-4])(?:[^0-9]|$)", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?:^|[^0-9])(19\d{2}|20\d{2})(?:[^0-9]|$)")


class QDataLakeError(FileNotFoundError):
    """Raised when qdata root or required market_data table cannot be located."""


def canonicalize_a_share_symbol(raw: object) -> str:
    """Normalize symbol formats into canonical '<6-digit>.SH/.SZ/.BJ' (aligned with qdata v2 or legacy Parquet)."""
    if raw is None or raw is pd.NA or raw is pd.NaT or isinstance(raw, bool):
        return ""
    if isinstance(raw, float) and np.isnan(raw):
        return ""
    try:
        if bool(pd.isna(raw)):
            return ""
    except (TypeError, ValueError):
        pass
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
    if len(s) == 8 and s[:2] in {"SH", "SZ", "BJ"} and s[2:].isdigit():
        return f"{s[2:]}.{s[:2]}"
    if s.isdigit() and len(s) == 6:
        if s.startswith(("6", "5", "90")):
            return f"{s}.SH"
        if s.startswith(("8", "4", "92")):
            return f"{s}.BJ"
        return f"{s}.SZ"
    return s


def _resolve_table_dir(qdata_root: Path, table_name: str) -> Path:
    if (
        not isinstance(table_name, str)
        or not table_name
        or table_name.strip() != table_name
        or table_name in {".", ".."}
        or ".." in table_name
        or "/" in table_name
        or "\\" in table_name
        or "\x00" in table_name
        or "\n" in table_name
        or "\r" in table_name
    ):
        raise QDataLakeError(f"Invalid qdata table_name={table_name!r}")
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


_TZ_SUFFIX_RE = re.compile(r"(?:[Zz]|[+-]\d{2}:?\d{2})$")


def _to_naive_timestamp(val: str | int | pd.Timestamp) -> pd.Timestamp:
    if isinstance(val, bool):
        raise ValueError(f"Invalid timestamp value: {val!r}")
    if isinstance(val, numbers.Integral):
        ival = int(val)
        if 10000101 <= ival <= 99991231:
            ts = pd.to_datetime(str(ival), format="%Y%m%d", errors="coerce")
        else:
            raise ValueError(f"Invalid integer timestamp value (expected 8-digit YYYYMMDD): {val!r}")
    elif isinstance(val, numbers.Real):
        raise ValueError(f"Invalid numeric timestamp value (expected date string or YYYYMMDD int): {val!r}")
    elif isinstance(val, str):
        s_val = val.strip()
        if re.fullmatch(r"\d{8}", s_val):
            ts = pd.to_datetime(s_val, format="%Y%m%d", errors="coerce")
        else:
            try:
                ts = pd.Timestamp(_TZ_SUFFIX_RE.sub("", s_val))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Invalid timestamp value: {val!r}") from exc
    else:
        try:
            ts = pd.Timestamp(val)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid timestamp value: {val!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"Invalid/NaT timestamp value: {val!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    """Convert a column to numeric float/int, scrubbing bool-dtype, object-bool, and +/-inf to NaN."""
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(np.nan, index=series.index, dtype=np.float64)
    s = series
    if s.dtype == object:
        s = s.where(~s.map(lambda x: isinstance(x, bool)), np.nan)
        out = pd.to_numeric(s, errors="coerce")
    elif not pd.api.types.is_numeric_dtype(s):
        out = pd.to_numeric(s, errors="coerce")
    else:
        out = s
    if pd.api.types.is_float_dtype(out):
        out = out.replace([float("inf"), float("-inf")], float("nan"))
    return out


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    """Coerce bool, nullable boolean, numeric 0/1, or string true/false flags to strict bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0.0)
    s_str = series.astype("string").str.strip().str.lower()
    true_vals = {"true", "1", "1.0", "yes", "y", "t"}
    return s_str.isin(true_vals).fillna(False).astype(bool)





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
    min_dt = _to_naive_timestamp(start_date) if start_date is not None else None
    max_dt = _to_naive_timestamp(end_date) if end_date is not None else None
    if as_of is not None:
        as_of_dt = _to_naive_timestamp(as_of)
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
    return kept


_NUMERIC_MARKET_COLS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "amount",
    "adj_factor",
    "adv20",
)


def _standardize_partition_cols(df: pd.DataFrame) -> pd.DataFrame:
    for col in _SYMBOL_COL_CANDIDATES:
        if col in df.columns:
            df["symbol"] = df[col].map(canonicalize_a_share_symbol)
            break
    for dcol in ("date", "trade_date"):
        if dcol in df.columns:
            df["date"] = _normalize_date_col(df[dcol])
            break
    for num_col in _NUMERIC_MARKET_COLS:
        if num_col in df.columns and (
            pd.api.types.is_bool_dtype(df[num_col])
            or not pd.api.types.is_numeric_dtype(df[num_col])
        ):
            df[num_col] = _coerce_numeric_series(df[num_col])
    return df


def _read_parquet_projected(path: Path, columns: Sequence[str] | None) -> pd.DataFrame:
    if not columns:
        return _standardize_partition_cols(pd.read_parquet(path))
    import pyarrow.parquet as pq

    avail = set(pq.read_schema(path).names)
    req = [c for c in columns if c in avail]
    return _standardize_partition_cols(pd.read_parquet(path, columns=req or None))


def load_qdata_table(
    qdata_root: str | Path | None,
    table_name: str,
    *,
    _client: Any = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    as_of: str | pd.Timestamp | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load a partitioned ZSTD Parquet table from qdata v2 or legacy Parquet with partition/column pruning and strict PIT."""
    resolved = resolve_qdata_root(qdata_root)
    if not resolved:
        raise QDataLakeError(
            f"qdata root not specified; pass --qdata-root or set "
            f"{ENV_QDATA_ROOT} / {ENV_QDATA_MARKET_DATA_DIR}"
        )
    start_ts = _to_naive_timestamp(start_date) if start_date is not None else None
    end_ts = _to_naive_timestamp(end_date) if end_date is not None else None
    as_of_ts = _to_naive_timestamp(as_of) if as_of is not None else None
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ValueError(
            f"start_date ({start_date!r}) must be <= end_date ({end_date!r})"
        )
    root = Path(resolved)

    proj_cols: list[str] | None = None
    if columns is not None:
        if isinstance(columns, (str, bytes)):
            raise ValueError(
                f"columns must be a sequence of column names, not bare {type(columns).__name__}"
            )
        col_list = list(columns)
        if not all(isinstance(c, str) for c in col_list):
            raise ValueError("columns entries must all be strings")
        proj_cols = list(
            dict.fromkeys(
                [*col_list, *_SYMBOL_COL_CANDIDATES, "date", "trade_date"]
            )
        )

    client = _client
    if client is None:
        manifest = publication(root)
        if manifest:
            client = open_snapshot(manifest)
    pit_enforced = False
    if client is not None:
        dataset = table_name.removeprefix("meta/") if isinstance(table_name, str) else ""
        if (
            not dataset
            or dataset.strip() != dataset
            or dataset in {".", ".."}
            or ".." in dataset
            or "/" in dataset
            or "\\" in dataset
            or "\x00" in dataset
            or "\n" in dataset
            or "\r" in dataset
        ):
            raise QDataLakeError(f"Invalid qdata table_name={table_name!r}")
        if not client.catalog.snapshot_partitions(client.resolved_snapshot_id, dataset):
            raise QDataLakeError(f"{table_name!r} absent from qdata snapshot {client.resolved_snapshot_id}")
        contract = client.contracts.get(dataset)
        pit_enforced = (
            as_of_ts is not None and contract.time_semantics.pit_policy == "required"
        )
        df = query_frame(client, dataset, start=start_ts, end=end_ts, as_of=as_of_ts, columns=proj_cols)
        df = _standardize_partition_cols(df)
    else:
        target = _resolve_table_dir(root, table_name)
        if target.is_file():
            df = _read_parquet_projected(target, proj_cols)
        else:
            all_files = sorted(target.glob("*.parquet"))
            if not all_files:
                raise QDataLakeError(f"No .parquet partitions found in {target}")
            files = _prune_partition_files(
                all_files, start_date=start_date, end_date=end_date, as_of=as_of
            )
            if not files:
                empty_cols = list(dict.fromkeys(["date", "symbol", *columns])) if columns is not None else []
                return pd.DataFrame(columns=empty_cols)
            parts = [_read_parquet_projected(f, proj_cols) for f in files]
            non_empty = [p for p in parts if not p.empty]
            df = pd.concat(non_empty, ignore_index=True) if non_empty else parts[0]

    if "date" in df.columns:
        if start_ts is not None:
            df = df[df["date"] >= start_ts]
        if end_ts is not None:
            df = df[df["date"] <= end_ts]
        if as_of_ts is not None:
            df = df[df["date"] <= as_of_ts]
    elif as_of_ts is not None and not df.empty and not pit_enforced:
        raise QDataLakeError(
            f"qdata table {table_name!r} missing required 'date' column for PIT as_of={as_of!r}"
        )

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
    if (
        isinstance(warmup_calendar_days, bool)
        or not isinstance(warmup_calendar_days, int)
        or warmup_calendar_days < 0
    ):
        raise ValueError(
            f"warmup_calendar_days must be a non-negative integer, got {warmup_calendar_days!r}"
        )
    if start_date is not None and end_date is not None:
        if _to_naive_timestamp(start_date) > _to_naive_timestamp(end_date):
            raise ValueError(
                f"start_date ({start_date!r}) must be <= end_date ({end_date!r})"
            )
    fetch_start: pd.Timestamp | None = None
    if start_date is not None:
        req_start = _to_naive_timestamp(start_date)
        fetch_start = (
            req_start - pd.Timedelta(days=warmup_calendar_days)
            if warmup_calendar_days > 0
            else req_start
        )

    manifest = publication(resolve_qdata_root(qdata_root))
    client = open_snapshot(manifest) if manifest else None
    df = load_qdata_table(
        qdata_root,
        table_name,
        _client=client,
        start_date=fetch_start,
        end_date=end_date,
        as_of=as_of,
        columns=columns,
    )
    if df.empty:
        if len(df.columns) == 0:
            return pd.DataFrame(
                columns=[
                    "date", "symbol", "open", "close", "vwap", "amount",
                    "adv20", "is_suspended", "is_limit_up", "is_limit_down", "industry",
                ]
            )
        return df
    missing_req = [c for c in ("date", "symbol") if c not in df.columns]
    if missing_req:
        raise QDataLakeError(
            f"qdata table {table_name!r} missing required columns: {missing_req}"
        )
    df = df[df["date"].notna()]
    df = df[df["symbol"].astype(str).str.strip() != ""]
    if df.empty:
        return df.reset_index(drop=True)

    for num_col in _NUMERIC_MARKET_COLS:
        if num_col in df.columns:
            df[num_col] = _coerce_numeric_series(df[num_col])
    if "open" not in df.columns and "close" in df.columns:
        df["open"] = df["close"]
    if "vwap" not in df.columns and "close" in df.columns:
        df["vwap"] = df["close"]
    has_amount_col = "amount" in df.columns
    has_volume_col = "volume" in df.columns
    if not has_amount_col:
        df["amount"] = 0.0
    else:
        df["amount"] = df["amount"].astype(np.float64).replace(
            [float("inf"), float("-inf")], float("nan")
        )
    if "is_suspended" not in df.columns:
        if has_volume_col and has_amount_col:
            df["is_suspended"] = (
                (df["volume"].astype(np.float64).fillna(0.0) <= 0.0)
                & (df["amount"].fillna(0.0) <= 0.0)
            )
        elif has_volume_col:
            df["is_suspended"] = df["volume"].astype(np.float64).fillna(0.0) <= 0.0
        elif has_amount_col:
            df["is_suspended"] = df["amount"].fillna(0.0) <= 0.0
        else:
            df["is_suspended"] = False
    if "is_limit_up" not in df.columns:
        df["is_limit_up"] = False
    if "is_limit_down" not in df.columns:
        df["is_limit_down"] = False
    for flag_col in ("is_suspended", "is_limit_up", "is_limit_down"):
        df[flag_col] = _coerce_bool_series(df[flag_col])
    if "industry" not in df.columns:
        df["industry"] = "ETF" if "etf" in table_name.lower() else "UNKNOWN"

    df = (
        df.sort_values(["symbol", "date"])
        .drop_duplicates(subset=["symbol", "date"], keep="last")
        .reset_index(drop=True)
    )

    # Optional causal join of daily/adj_factor for stock_daily split/dividend-adjusted analytics
    if apply_adj_factor and "adj_factor" not in df.columns:
        if table_name == "stock_daily":
            try:
                adj = load_qdata_table(
                    qdata_root,
                    "adj_factor",
                    _client=client,
                    start_date=fetch_start,
                    end_date=end_date,
                    as_of=as_of,
                    columns=("symbol", "date", "adj_factor"),
                )
            except QDataLakeError:
                adj = pd.DataFrame()
            if not adj.empty and {"symbol", "date", "adj_factor"}.issubset(adj.columns):
                adj["adj_factor"] = _coerce_numeric_series(adj["adj_factor"])
                adj = adj.drop_duplicates(subset=["symbol", "date"], keep="last")
                df = (
                    df.merge(
                        adj[["symbol", "date", "adj_factor"]],
                        on=["symbol", "date"],
                        how="left",
                        sort=False,
                    )
                    .sort_values(["symbol", "date"])
                    .reset_index(drop=True)
                )
                df["adj_factor"] = (
                    df.groupby("symbol", sort=False)["adj_factor"].ffill().fillna(1.0)
                )
            else:
                df["adj_factor"] = 1.0
        else:
            df["adj_factor"] = 1.0

    if "adj_factor" in df.columns:
        adj_s = _coerce_numeric_series(df["adj_factor"])
        df["adj_factor"] = adj_s.where(adj_s > 0.0)
        df["adj_factor"] = df.groupby("symbol", sort=False)["adj_factor"].ffill().fillna(1.0)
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
        df = df[df["date"] >= _to_naive_timestamp(start_date)].reset_index(drop=True)

    if compact:
        for col in (
            "open",
            "high",
            "low",
            "close",
            "vwap",
            "volume",
            "adj_factor",
            "hfq_close",
            "hfq_open",
        ):
            if col in df.columns and pd.api.types.is_float_dtype(df[col]):
                df[col] = df[col].astype(np.float32)

    return df


def load_flat_market_panel(
    market_data_path: str | Path,
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load a flat Parquet/CSV fallback market panel with standardized dates, symbols, numerics, and window filtering."""
    start_ts = _to_naive_timestamp(start_date) if start_date is not None else None
    end_ts = _to_naive_timestamp(end_date) if end_date is not None else None
    as_of_ts = _to_naive_timestamp(as_of) if as_of is not None else None
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ValueError(
            f"start_date ({start_date!r}) must be <= end_date ({end_date!r})"
        )
    mp = Path(market_data_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Market data file not found: {mp}")
    if mp.suffix.lower() == ".parquet":
        df = pd.read_parquet(mp)
    else:
        sym_dtypes: dict[str, str] = {c: "string" for c in _SYMBOL_COL_CANDIDATES}
        df = pd.read_csv(mp, dtype=sym_dtypes)
    df = _standardize_partition_cols(df)
    for num_col in _NUMERIC_MARKET_COLS:
        if num_col in df.columns:
            df[num_col] = _coerce_numeric_series(df[num_col])
    if "date" not in df.columns:
        if as_of_ts is not None or start_ts is not None or end_ts is not None:
            raise QDataLakeError(
                f"Flat market panel {mp.name!r} missing required 'date' column for window/PIT filtering"
            )
    else:
        df = df[df["date"].notna()]
        if start_ts is not None:
            df = df[df["date"] >= start_ts]
        if end_ts is not None:
            df = df[df["date"] <= end_ts]
        if as_of_ts is not None:
            df = df[df["date"] <= as_of_ts]
    for flag_col in ("is_suspended", "is_limit_up", "is_limit_down"):
        if flag_col in df.columns:
            df[flag_col] = _coerce_bool_series(df[flag_col])
    if "symbol" in df.columns:
        df = df[df["symbol"].astype(str).str.strip() != ""]
    if "symbol" in df.columns and "date" in df.columns and not df.empty:
        df = df.sort_values(["symbol", "date"]).drop_duplicates(
            subset=["symbol", "date"], keep="last"
        )
    return df.reset_index(drop=True)

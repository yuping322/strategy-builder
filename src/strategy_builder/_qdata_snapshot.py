"""Resolve a portable qdata v2 publication once, before reading any tables."""

from __future__ import annotations

import numbers
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

_TZ_SUFFIX_RE = re.compile(r"(?:[Zz]|[+-]\d{2}:?\d{2})$")


def _normalize_query_date(val: Any) -> pd.Timestamp | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Invalid query date value: {val!r}")
    if isinstance(val, numbers.Integral):
        ival = int(val)
        if 10000101 <= ival <= 99991231:
            ts = pd.to_datetime(str(ival), format="%Y%m%d", errors="coerce")
        else:
            raise ValueError(f"Invalid integer query date value (expected 8-digit YYYYMMDD): {val!r}")
    elif isinstance(val, numbers.Real):
        raise ValueError(
            f"Invalid numeric query date value (expected date string or YYYYMMDD int): {val!r}"
        )
    elif isinstance(val, str):
        s_val = val.strip()
        if re.fullmatch(r"\d{8}", s_val):
            ts = pd.to_datetime(s_val, format="%Y%m%d", errors="coerce")
        else:
            try:
                ts = pd.Timestamp(_TZ_SUFFIX_RE.sub("", s_val))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Invalid query date value: {val!r}") from exc
    else:
        try:
            ts = pd.Timestamp(val)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid query date value: {val!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"Invalid/NaT query date value: {val!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def publication(root: Path | None) -> Path | None:
    # Legacy directory readers remain usable without the optional SDK.
    if root is None:
        return None
    base = root.expanduser()
    if base.name in {"market_data", "snapshots"}:
        base = base.parent
    if (os.environ.get("QDATA_SNAPSHOT_ID", "").strip() in {"", "latest"}
            and not (base / "snapshots").exists() and not (base / "canonical").exists()):
        return None
    from qdata.api.publication import publication as resolve

    return resolve(base)


def open_snapshot(path: Path) -> Any:
    import qdata

    if not qdata.__version__.startswith("2."):
        raise RuntimeError("Install qdata v2 with pip install -r requirements-qdata.txt")
    return qdata.open_client(path.parent.parent, snapshot=path.stem).snapshot(path.stem)


def query_frame(
    client: Any,
    dataset: str,
    *,
    start: Any = None,
    end: Any = None,
    as_of: Any = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    from qdata import DataQuery

    contract = client.contracts.get(dataset)
    time = contract.time_semantics
    daily = time.business_time_field == "date"
    pit = time.pit_policy == "required"
    start_ts = _normalize_query_date(start)
    end_ts = _normalize_query_date(end)
    as_of_ts = _normalize_query_date(as_of)
    effective_end_ts = end_ts
    if as_of_ts is not None:
        effective_end_ts = as_of_ts if effective_end_ts is None else min(effective_end_ts, as_of_ts)
    cutoff_ts = as_of_ts if as_of_ts is not None else end_ts
    if pit and cutoff_ts is None:
        raise ValueError(f"{dataset} requires as_of or end_date")
    projection = tuple(c for c in columns or () if c in contract.field_names)
    result = client.query(
        DataQuery(
            dataset,
            snapshot_id=client.resolved_snapshot_id,
            columns=projection,
            start=start_ts.strftime("%Y-%m-%d") if (daily and start_ts is not None) else None,
            end=(
                effective_end_ts.strftime("%Y-%m-%d")
                if (daily and effective_end_ts is not None)
                else None
            ),
            knowledge_time=cutoff_ts.strftime("%Y-%m-%d") if (pit and cutoff_ts is not None) else None,
        )
    )
    result.raise_for_failure()
    if any(w.code == "PARTITION_UNREADABLE" for w in result.warnings):
        raise RuntimeError(f"Unreadable qdata partition: {dataset} @ {result.snapshot_id}")
    frame = result.to_pandas()
    if not frame.empty:
        frame = frame.drop(columns=list(result.coverage.missing_fields), errors="ignore")
    return frame

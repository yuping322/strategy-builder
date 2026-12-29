"""Deterministic ZSTD Parquet target-weights exporter aligned with strategy-evaluation v0.3.2."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from strategy_builder.contract import (
    compute_weights_sha256,
    is_safe_identifier,
    validate_target_weights_frame,
)


@dataclass(frozen=True)
class ExportedWeightsArtifact:
    strategy_id: str
    preset_name: str
    parquet_path: Path
    meta_path: Path
    weights_sha256: str
    row_count: int
    date_count: int


def export_target_weights(
    df: pd.DataFrame,
    *,
    strategy_id: str,
    preset_name: str,
    output_dir: str | Path,
    max_single_stock_weight: float | None = None,
    valid_dates: Sequence[Any] | pd.Series | pd.Index | None = None,
) -> ExportedWeightsArtifact:
    """Validate and atomically write target weights to ZSTD Parquet with SHA-256 checksum."""
    if not is_safe_identifier(strategy_id) or not is_safe_identifier(preset_name):
        raise ValueError(f"Unsafe path identifier in {strategy_id!r}:{preset_name!r}")
    norm, errs = validate_target_weights_frame(
        df,
        max_single_stock_weight=max_single_stock_weight,
        valid_dates=valid_dates,
    )
    if errs:
        raise ValueError(
            f"Refusing to export invalid target weights for {strategy_id}:{preset_name}: {errs}"
        )

    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError(f"output_dir must be a non-empty path, got {output_dir!r}")
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    parquet_path = out_root / f"{strategy_id}__{preset_name}.parquet"
    meta_path = out_root / f"{strategy_id}__{preset_name}.meta.json"

    weights_sha256 = compute_weights_sha256(norm)

    write_df = norm.loc[:, ["date", "symbol", "weight"]].copy()
    write_df["date"] = pd.to_datetime(write_df["date"]).dt.date
    write_df["symbol"] = write_df["symbol"].astype(str)
    write_df["weight"] = write_df["weight"].astype("float64")

    schema = pa.schema(
        [
            ("date", pa.date32()),
            ("symbol", pa.string()),
            ("weight", pa.float64()),
        ]
    )
    table = pa.Table.from_pandas(write_df, schema=schema, preserve_index=False)

    tmp_path = parquet_path.with_suffix(".parquet.tmp")
    try:
        pq.write_table(table, tmp_path, compression="zstd")
        tmp_path.replace(parquet_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    date_count = int(norm["date"].nunique())
    meta = {
        "schema_version": "strategy_builder_weights/1.0",
        "strategy_id": strategy_id,
        "preset_name": preset_name,
        "weights_sha256": weights_sha256,
        "row_count": int(len(norm)),
        "date_count": date_count,
        "start_date": pd.Timestamp(norm["date"].min()).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(norm["date"].max()).strftime("%Y-%m-%d"),
        "parquet_file": parquet_path.name,
    }
    meta_tmp = meta_path.with_suffix(".json.tmp")
    try:
        meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        meta_tmp.replace(meta_path)
    except Exception:
        meta_tmp.unlink(missing_ok=True)
        raise

    return ExportedWeightsArtifact(
        strategy_id=strategy_id,
        preset_name=preset_name,
        parquet_path=parquet_path,
        meta_path=meta_path,
        weights_sha256=weights_sha256,
        row_count=int(len(norm)),
        date_count=date_count,
    )

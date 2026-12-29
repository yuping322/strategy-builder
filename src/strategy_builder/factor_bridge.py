"""Manifest-locked factor panel bridge for factor-evaluation -> strategy-builder.

Enforces two industrial-grade redlines at runtime:
1. Every `usage: primary` factor declared in `card.yaml` must exist in
   `admitted_factors_manifest.json`, have `gate6_pass=True`, and NOT be
   `GATE_ONLY` or `ENTRY_OVERLAY`.
2. Every primary factor column is automatically oriented by its locked manifest
   `direction` (+1 or -1) so strategy code can never accidentally invert sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from strategy_builder.contract import StrategyCard
from strategy_builder.manifest_loader import (
    FactorManifest,
    load_factor_manifest,
    validate_card_against_manifest,
)
from strategy_builder.qdata_bridge import (
    _normalize_date_col,
    _to_naive_timestamp,
    canonicalize_a_share_symbol,
)


@dataclass(frozen=True)
class OrientedFactorPanel:
    """Strictly PIT-sliced, direction-locked factor panel ready for strategy consumption."""

    frame: pd.DataFrame
    primary_columns: tuple[str, ...]
    gate_columns: tuple[str, ...]
    manifest_commit: str | None
    overlay_columns: tuple[str, ...] = ()


def apply_manifest_directions(
    factor_df: pd.DataFrame,
    *,
    card: StrategyCard,
    manifest: FactorManifest | str | Path,
    as_of: str | pd.Timestamp | None = None,
) -> OrientedFactorPanel:
    """Validate card against manifest, enforce PIT cutoff, and orient primary factor columns."""
    mf = manifest if isinstance(manifest, FactorManifest) else load_factor_manifest(manifest)
    val = validate_card_against_manifest(card, mf)
    if not val.passed:
        raise ValueError("Card failed factor manifest validation: " + "; ".join(val.reasons))

    if factor_df.columns.duplicated().any():
        dups = factor_df.columns[factor_df.columns.duplicated()].tolist()
        raise ValueError(f"factor_df contains duplicate columns: {dups}")
    if not {"date", "symbol"}.issubset(factor_df.columns):
        raise ValueError("factor_df must contain 'date' and 'symbol' columns")

    out = factor_df.copy()
    out["date"] = _normalize_date_col(out["date"]).dt.normalize()
    out["symbol"] = out["symbol"].map(canonicalize_a_share_symbol)
    if out["date"].isna().any():
        raise ValueError("factor_df contains NaT/invalid date values")
    if (out["symbol"] == "").any():
        raise ValueError("factor_df contains missing/empty symbol values")
    if as_of is not None:
        out = out[out["date"] <= _to_naive_timestamp(as_of)].copy()

    primary_cols: list[str] = []
    gate_cols: list[str] = []
    overlay_cols: list[str] = []

    for dep in card.factor_deps:
        fid = dep.factor_id
        if fid not in out.columns:
            raise KeyError(f"Declared factor column {fid!r} missing from factor_df")
        if dep.usage == "primary":
            if pd.api.types.is_bool_dtype(out[fid]) or (
                out[fid].dtype == object
                and bool(out[fid].map(lambda x: isinstance(x, bool)).any())
            ):
                raise ValueError(f"Primary factor column {fid!r} must be numeric, got boolean dtype/values")
            direction = mf.get_direction(fid)
            oriented_col = f"{fid}__oriented"
            vals = pd.to_numeric(out[fid], errors="coerce").replace([float("inf"), float("-inf")], float("nan"))
            out[oriented_col] = vals * float(direction)
            if oriented_col not in primary_cols:
                primary_cols.append(oriented_col)
        elif dep.usage == "overlay":
            if fid not in overlay_cols:
                overlay_cols.append(fid)
        else:
            if fid not in gate_cols:
                gate_cols.append(fid)

    out = (
        out.sort_values(["symbol", "date"], kind="mergesort")
        .drop_duplicates(subset=["symbol", "date"], keep="last")
        .reset_index(drop=True)
    )
    return OrientedFactorPanel(
        frame=out,
        primary_columns=tuple(primary_cols),
        gate_columns=tuple(gate_cols),
        manifest_commit=val.manifest_commit,
        overlay_columns=tuple(overlay_cols),
    )

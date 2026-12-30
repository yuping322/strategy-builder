"""Assemble the one canonical developer/SE panel. No model code runs here."""

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contract import CANONICAL_A_SHARE_SYMBOL_RE, StrategyCard, canonicalize_a_share_symbol
from .factor_bridge import apply_manifest_directions
from .manifest_loader import load_factor_manifest
from .qdata_bridge import load_qdata_market_panel

KEYS = ["date", "symbol"]


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition: object, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    require(not df.empty and df.columns.is_unique and set(KEYS) <= set(df), "invalid panel keys")
    df = df.copy()
    df["date"] = pd.to_datetime(df.date.astype(str), errors="raise").dt.normalize()
    df["symbol"] = df.symbol.map(canonicalize_a_share_symbol)
    require(
        df.date.notna().all()
        and df.date.dt.tz is None
        and df.symbol.str.fullmatch(CANONICAL_A_SHARE_SYMBOL_RE).all()
        and not df.duplicated(KEYS).any(),
        "duplicate or invalid date/symbol",
    )
    if "known_at" in df:
        stamps = pd.to_datetime(df.known_at)
        require(
            stamps.dt.tz is not None
            and (stamps <= df.date.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=15)).all(),
            "known_at unavailable at decision close",
        )
    return df.sort_values(KEYS).reset_index(drop=True)


def from_lake(root: Path, snapshot: str, start: str, end: str, ids: list[str]) -> pd.DataFrame:
    from qdata.api.publication import publication

    require(
        snapshot and snapshot.lower() not in {"current", "latest"} and start and end,
        "pin snapshot, start and end",
    )
    manifest = publication(root, snapshot)
    require(manifest and manifest.stem == snapshot, "snapshot unavailable")
    digest = checksum(manifest)
    old = os.environ.get("QDATA_SNAPSHOT_ID")
    os.environ["QDATA_SNAPSHOT_ID"] = snapshot
    try:
        df = normalize(load_qdata_market_panel(root, start_date=start, end_date=end, compact=False))
    finally:
        if old is None:
            del os.environ["QDATA_SNAPSHOT_ID"]
        else:
            os.environ["QDATA_SNAPSHOT_ID"] = old
    for fid in ids:
        import factor_compute as fc

        spec = fc.CATALOG.get(fid)
        require(spec.status == "active" and fid not in df, "inactive or colliding FC field")
        values = fc.get_factors_from_qdata(
            fid,
            str(root),
            snapshot=snapshot,
            start=start,
            end=end,
            as_of=end,
            symbols=df.symbol.unique().tolist(),
            universe=(),
            strict=True,
            price_adjustment="hfq",
            output="long",
        )
        require(
            list(values.index.names) == KEYS and list(values.columns) == [spec.name],
            "FC schema mismatch",
        )
        # One additional session of lag after native publication filters.
        wide = values[spec.name].unstack().reindex(index=sorted(df.date.unique())).shift(1)
        df[fid] = wide.stack().reindex(pd.MultiIndex.from_frame(df[KEYS])).to_numpy()
    require(checksum(manifest) == digest, "snapshot changed")
    return df


def catalog(panel: pd.DataFrame, manifest: Path) -> dict[str, Any]:
    require(
        all(isinstance(c, str) and not c.endswith("__oriented") for c in panel),
        "invalid column or pre-oriented factor",
    )
    factors = {}
    if manifest.exists():
        mf = load_factor_manifest(manifest, require_sha256=True)
        for fid, entry in mf.factors.items():
            if fid in panel:
                require(
                    fid
                    not in KEYS
                    + [
                        "adv20",
                        "is_limit_up",
                        "is_limit_down",
                        "adj_factor",
                        "hfq_close",
                        "hfq_open",
                        "open",
                        "high",
                        "low",
                        "close",
                        "vwap",
                        "volume",
                        "amount",
                        "industry",
                        "eligible",
                        "is_suspended",
                        "known_at",
                        "regime",
                    ]
                    and fid + "__oriented" not in panel,
                    "factor/market column collision",
                )
                factors[fid] = {**asdict(entry), "coverage": float(panel[fid].notna().mean())}
    require(all(not c.startswith("fc_") or c in factors for c in panel), "unregistered fc_ factor")
    return {
        "data": {c: str(t) for c, t in panel.dtypes.items() if c not in factors},
        "factors": factors,
        "through": str(panel.date.max().date()),
        "sessions": panel.date.nunique(),
    }


def assemble(
    df: pd.DataFrame, card: StrategyCard, manifest: Path, info: dict[str, Any]
) -> pd.DataFrame:
    require(set(df) == set(info["data"]) | set(info["factors"]), "input schema changed")
    market = df[list(info["data"])].copy()
    if card.signal_origin == "non_factor":
        require(not card.factor_deps, "non-factor cannot declare factors")
        return market
    mf = load_factor_manifest(manifest, require_sha256=True)
    require(any(d.usage == "primary" for d in card.factor_deps), "missing primary factor")
    factors = df[KEYS].copy()
    for dep in card.factor_deps:
        fid = dep.factor_id
        require(fid in info["factors"], f"missing factor {fid}")
        entry = mf.factors[fid]
        if entry.route in {"GATE_ONLY", "ENTRY_OVERLAY", "REGIME_SCOPED"}:
            require(
                (entry.route, dep.usage) in {("GATE_ONLY", "gate"), ("ENTRY_OVERLAY", "overlay")},
                f"invalid route {fid}",
            )
        if dep.usage == "primary":
            require(entry.best_horizon == card.hold_days, f"horizon mismatch {fid}")
        vals = pd.to_numeric(df[fid], errors="raise")
        require(vals.dtype.kind in "ifu" and not np.isinf(vals).any(), f"invalid factor {fid}")
        if entry.target_regimes:
            require("regime" in df, "regime labels required")
            vals = vals.where(df.regime.isin(entry.target_regimes))
        require(vals.notna().any(), f"no coverage for {fid}")
        factors[fid] = vals
    oriented = apply_manifest_directions(factors, card=card, manifest=mf)
    cols = [*oriented.primary_columns, *oriented.gate_columns, *oriented.overlay_columns]
    return market.merge(oriented.frame[KEYS + cols], on=KEYS, validate="one_to_one")

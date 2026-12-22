"""Zero-dependency StrategyContract schemas aligned with strategy-evaluation v0.3.3."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
import yaml

ALLOWED_TRACKS = ("low_freq", "mid_freq", "event_pulse")
ALLOWED_EXECUTION_TIMINGS = (
    "t_close_to_t1_open",
    "t_close_to_t1_vwap",
    "t1_premarket_0915",
)
ALLOWED_REBALANCE_TYPES = ("periodic", "event")
ALLOWED_SIGNAL_ORIGINS = ("factor", "non_factor")
ALLOWED_FACTOR_USAGES = ("primary", "gate", "overlay")
ALLOWED_SIGNAL_SEMANTICS = ("auto", "target_portfolio", "entry_cohort")
REQUIRED_WEIGHT_COLUMNS = ("date", "symbol", "weight")
MAX_PRESETS = 3


@dataclass(frozen=True)
class FactorDependency:
    factor_id: str
    usage: str = "primary"  # "primary", "gate", or "overlay"

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not self.factor_id or not isinstance(self.factor_id, str):
            errs.append("factor_deps entry missing non-empty factor_id")
        if self.usage not in ALLOWED_FACTOR_USAGES:
            errs.append(
                f"factor_deps[{self.factor_id}] invalid usage={self.usage!r}; "
                f"allowed={ALLOWED_FACTOR_USAGES}"
            )
        return errs


@dataclass(frozen=True)
class PresetSpec:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    tranche_divisor: int | None = None
    description: str = ""

    def validate(self, rebalance_type: str) -> list[str]:
        errs: list[str] = []
        if not self.name or not isinstance(self.name, str):
            errs.append("preset missing non-empty name")
        if rebalance_type == "periodic":
            if self.tranche_divisor is None or int(self.tranche_divisor) < 1:
                errs.append(
                    f"preset[{self.name}] periodic strategy requires tranche_divisor >= 1"
                )
        return errs


@dataclass(frozen=True)
class StrategyCard:
    strategy_id: str
    track: str
    rebalance_type: str
    execution_timing: str
    required_data_feeds: tuple[str, ...]
    max_portfolio_weight: float
    max_single_stock_weight: float = 0.06
    max_industry_weight: float = 0.20
    signal_origin: str = "factor"
    factor_deps: tuple[FactorDependency, ...] = ()
    presets: tuple[PresetSpec, ...] = ()
    family_id: str = ""
    version: str = "1.0.0"
    description: str = ""
    benchmark: str = ""
    signal_semantics: str = "auto"
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def effective_family_id(self) -> str:
        return self.family_id or self.strategy_id

    def get_preset(self, name: str | None = None) -> PresetSpec:
        if not self.presets:
            raise ValueError(f"StrategyCard {self.strategy_id!r} has no presets")
        if name is None:
            return self.presets[0]
        for p in self.presets:
            if p.name == name:
                return p
        raise KeyError(f"Preset {name!r} not found in {self.strategy_id!r}")

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not self.strategy_id or not isinstance(self.strategy_id, str):
            errs.append("strategy_id must be a non-empty string")
        if self.track not in ALLOWED_TRACKS:
            errs.append(f"invalid track={self.track!r}; allowed={ALLOWED_TRACKS}")
        if self.rebalance_type not in ALLOWED_REBALANCE_TYPES:
            errs.append(
                f"invalid rebalance_type={self.rebalance_type!r}; "
                f"allowed={ALLOWED_REBALANCE_TYPES}"
            )
        if self.execution_timing not in ALLOWED_EXECUTION_TIMINGS:
            errs.append(
                f"invalid execution_timing={self.execution_timing!r}; "
                f"allowed={ALLOWED_EXECUTION_TIMINGS}"
            )
        if self.signal_semantics not in ALLOWED_SIGNAL_SEMANTICS:
            errs.append(
                f"invalid signal_semantics={self.signal_semantics!r}; "
                f"allowed={ALLOWED_SIGNAL_SEMANTICS}"
            )
        if not self.required_data_feeds:
            errs.append("required_data_feeds must declare at least one feed")
        if not (0.0 < self.max_portfolio_weight <= 1.0):
            errs.append("max_portfolio_weight must be in (0, 1]")
        if not (0.0 < self.max_single_stock_weight <= 1.0):
            errs.append("max_single_stock_weight must be in (0, 1]")
        if not (0.0 < self.max_industry_weight <= 1.0):
            errs.append("max_industry_weight must be in (0, 1]")
        if self.signal_origin not in ALLOWED_SIGNAL_ORIGINS:
            errs.append(
                f"invalid signal_origin={self.signal_origin!r}; "
                f"allowed={ALLOWED_SIGNAL_ORIGINS}"
            )
        if self.signal_origin == "factor" and not self.factor_deps:
            errs.append("signal_origin='factor' requires non-empty factor_deps")
        for dep in self.factor_deps:
            errs.extend(dep.validate())
        if len(self.presets) == 0:
            errs.append("card must define at least 1 preset")
        if len(self.presets) > MAX_PRESETS:
            errs.append(
                f"too many presets ({len(self.presets)} > {MAX_PRESETS}); "
                "hard cap prevents preset inflation overfitting"
            )
        seen_names: set[str] = set()
        for preset in self.presets:
            if preset.name in seen_names:
                errs.append(f"duplicate preset name: {preset.name}")
            seen_names.add(preset.name)
            errs.extend(preset.validate(self.rebalance_type))
        return errs


@dataclass
class StrategyContext:
    """Duck-type compatible with strategy_evaluation.contracts.protocol.StrategyContext."""

    market_data: pd.DataFrame
    as_of: pd.Timestamp | None
    preset_params: dict[str, Any]
    card: Any
    seed: int = 0
    extra_feeds: dict[str, pd.DataFrame] = field(default_factory=dict)


class StrategyBuilder(Protocol):
    def __call__(self, ctx: StrategyContext) -> pd.DataFrame: ...


def _parse_factor_deps(raw_deps: Any) -> tuple[FactorDependency, ...]:
    if not raw_deps:
        return ()
    out: list[FactorDependency] = []
    for item in raw_deps:
        if isinstance(item, str):
            out.append(FactorDependency(factor_id=item, usage="primary"))
        elif isinstance(item, dict):
            out.append(
                FactorDependency(
                    factor_id=str(item.get("factor_id", "")),
                    usage=str(item.get("usage", "primary")),
                )
            )
    return tuple(out)


def _parse_presets(data: dict[str, Any]) -> tuple[PresetSpec, ...]:
    raw_presets = data.get("presets")
    top_td = data.get("tranche_divisor")
    if raw_presets is None:
        return (
            PresetSpec(
                name="default",
                params=dict(data.get("params", {}) or {}),
                tranche_divisor=int(top_td) if top_td is not None else None,
                description="default preset",
            ),
        )
    out: list[PresetSpec] = []
    if isinstance(raw_presets, dict):
        for name, cfg in raw_presets.items():
            cfg = cfg or {}
            td = cfg.get("tranche_divisor", top_td)
            out.append(
                PresetSpec(
                    name=str(name),
                    params=dict(cfg.get("params", cfg) or {}),
                    tranche_divisor=int(td) if td is not None else None,
                    description=str(cfg.get("description", "")),
                )
            )
    elif isinstance(raw_presets, list):
        for cfg in raw_presets:
            cfg = cfg or {}
            td = cfg.get("tranche_divisor", top_td)
            out.append(
                PresetSpec(
                    name=str(cfg.get("name", "")),
                    params=dict(cfg.get("params", {}) or {}),
                    tranche_divisor=int(td) if td is not None else None,
                    description=str(cfg.get("description", "")),
                )
            )
    return tuple(out)


def load_strategy_card(card_source: str | Path | dict[str, Any]) -> StrategyCard:
    if isinstance(card_source, (str, Path)):
        raw = yaml.safe_load(Path(card_source).read_text(encoding="utf-8")) or {}
    elif isinstance(card_source, dict):
        raw = dict(card_source)
    else:
        raise TypeError(f"Unsupported card_source type: {type(card_source)!r}")

    feeds = raw.get("required_data_feeds") or []
    sig_def = raw.get("signal_definition") or {}
    if not isinstance(sig_def, dict):
        sig_def = {}
    signal_semantics = str(
        raw.get("signal_semantics") or sig_def.get("signal_semantics") or "auto"
    ).strip().lower()

    return StrategyCard(
        strategy_id=str(raw.get("strategy_id", "")),
        track=str(raw.get("track", "low_freq")),
        rebalance_type=str(raw.get("rebalance_type", "periodic")),
        execution_timing=str(raw.get("execution_timing", "t_close_to_t1_vwap")),
        required_data_feeds=tuple(str(f) for f in feeds),
        max_portfolio_weight=float(raw.get("max_portfolio_weight", 0.25)),
        max_single_stock_weight=float(raw.get("max_single_stock_weight", 0.06)),
        max_industry_weight=float(raw.get("max_industry_weight", 0.20)),
        signal_origin=str(raw.get("signal_origin", "factor")),
        factor_deps=_parse_factor_deps(raw.get("factor_deps")),
        presets=_parse_presets(raw),
        family_id=str(raw.get("family_id", "")),
        version=str(raw.get("version", "1.0.0")),
        description=str(raw.get("description", "")),
        benchmark=str(raw.get("benchmark", "") or ""),
        signal_semantics=signal_semantics,
        raw=raw,
    )


def validate_target_weights_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    errs: list[str] = []
    if not isinstance(df, pd.DataFrame):
        return pd.DataFrame(columns=list(REQUIRED_WEIGHT_COLUMNS)), [
            f"builder must return pandas.DataFrame, got {type(df)!r}"
        ]
    missing = [c for c in REQUIRED_WEIGHT_COLUMNS if c not in df.columns]
    if missing:
        errs.append(f"target weights frame missing required columns: {missing}")
        return df, errs
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["symbol"] = out["symbol"].astype(str)
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    if out["weight"].isna().any():
        errs.append("target weights contain NaN/non-numeric values")
    if np.isinf(out["weight"].fillna(0.0)).any():
        errs.append("target weights contain +/-inf values")
    if (out["weight"] < -1e-12).any():
        errs.append("long-only A-share target weights contain negative values")
    if len(out) == 0 or (out["weight"].abs().sum() == 0.0):
        errs.append("target weights are silently empty or all zero")
    if out.duplicated(subset=["date", "symbol"]).any():
        errs.append("target weights contain duplicate (date, symbol) rows")
    if not out.empty and not out["weight"].isna().any():
        daily_gross = out.groupby("date")["weight"].sum()
        if (daily_gross > 1.0 + 1e-6).any():
            errs.append(f"daily gross target weight exceeds 1.0 (max={float(daily_gross.max()):.4f})")
    out = out.sort_values(["date", "symbol"]).reset_index(drop=True)
    return out, errs


def compute_weights_sha256(df: pd.DataFrame) -> str:
    if df.empty:
        return hashlib.sha256(b"EMPTY").hexdigest()
    norm = df.loc[:, ["date", "symbol", "weight"]].copy()
    norm["date"] = pd.to_datetime(norm["date"]).dt.strftime("%Y-%m-%d")
    norm["symbol"] = norm["symbol"].astype(str)
    norm["weight"] = norm["weight"].astype(float).round(8)
    norm = norm.sort_values(["date", "symbol"]).reset_index(drop=True)
    h = hashlib.sha256()
    for row in norm.itertuples(index=False, name=None):
        h.update(f"{row[0]}|{row[1]}|{row[2]:.8f}\n".encode())
    return h.hexdigest()

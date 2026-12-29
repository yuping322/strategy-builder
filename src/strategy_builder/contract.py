"""Zero-dependency StrategyContract schemas aligned with strategy-evaluation v0.3.5."""

from __future__ import annotations

import hashlib
import math
import numbers
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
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
ALLOWED_QUALIFIED_FUNCTIONS = ("RETURN", "PROTECTION", "DIVERSIFICATION", "EXECUTION")
ALLOWED_IMPLEMENTATION_FORMS = ("STANDALONE", "OVERLAY", "TIMING")
CANONICAL_A_SHARE_SYMBOL_RE = re.compile(r"\A\d{6}\.(?:SH|SZ|BJ)\Z")
REQUIRED_WEIGHT_COLUMNS = ("date", "symbol", "weight")
MAX_PRESETS = 3
SAFE_IDENTIFIER_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def is_safe_identifier(value: str) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and ".." not in value
        and bool(SAFE_IDENTIFIER_RE.match(value))
    )


def canonicalize_a_share_symbol(raw: object) -> str:
    """Normalize symbol formats into canonical '<6-digit>.SH/.SZ/.BJ'."""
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


@dataclass(frozen=True)
class FactorDependency:
    factor_id: str
    usage: str = "primary"  # "primary", "gate", or "overlay"

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not isinstance(self.factor_id, str) or not self.factor_id.strip():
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
        elif not is_safe_identifier(self.name):
            errs.append(f"preset name {self.name!r} contains unsafe path characters")
        if self.tranche_divisor is not None:
            td = self.tranche_divisor
            td_valid = (
                isinstance(td, int)
                and not isinstance(td, bool)
                and td >= 1
            )
            if not td_valid:
                errs.append(
                    f"preset[{self.name}] invalid tranche_divisor={td!r}; must be integer >= 1"
                )
        elif rebalance_type == "periodic" and self.tranche_divisor is None:
            errs.append(
                f"preset[{self.name}] periodic strategy requires tranche_divisor >= 1"
            )
        if not isinstance(self.params, dict):
            errs.append(
                f"preset[{self.name}] params must be a mapping, got {type(self.params).__name__}"
            )
        else:
            try:
                _normalize_param_value(self.params)
            except ValueError as exc:
                errs.append(f"preset[{self.name}] {exc}")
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
    hold_days: int = 1
    qualified_functions: tuple[str, ...] = ("RETURN",)
    implementation_form: str = "STANDALONE"
    max_gross_capacity_cny: float | None = None
    style_groups: tuple[str, ...] = ()
    approved_horizons: tuple[str, ...] = ("5D", "20D")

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
        elif not is_safe_identifier(self.strategy_id):
            errs.append(f"strategy_id {self.strategy_id!r} contains unsafe path characters")
        if self.family_id is not None and self.family_id != "" and not is_safe_identifier(self.family_id):
            errs.append(f"family_id {self.family_id!r} contains unsafe path characters")
        if not isinstance(self.version, str) or not self.version.strip():
            errs.append("version must be a non-empty string")
        if isinstance(self.hold_days, bool) or not isinstance(self.hold_days, int) or self.hold_days < 1:
            errs.append("hold_days must be a positive integer")
        if self.max_gross_capacity_cny is not None and (
            isinstance(self.max_gross_capacity_cny, bool)
            or not isinstance(self.max_gross_capacity_cny, (int, float))
            or not math.isfinite(float(self.max_gross_capacity_cny))
            or float(self.max_gross_capacity_cny) <= 0
        ):
            errs.append("max_gross_capacity_cny must be finite and positive")
        bad_funcs = [f for f in self.qualified_functions if f not in ALLOWED_QUALIFIED_FUNCTIONS]
        if not self.qualified_functions or bad_funcs:
            errs.append(
                f"invalid qualified_functions={self.qualified_functions!r}; "
                f"allowed={ALLOWED_QUALIFIED_FUNCTIONS}"
            )
        if self.implementation_form not in ALLOWED_IMPLEMENTATION_FORMS:
            errs.append(
                f"invalid implementation_form={self.implementation_form!r}; "
                f"allowed={ALLOWED_IMPLEMENTATION_FORMS}"
            )
        if any(not isinstance(h, str) or not h.strip() for h in self.approved_horizons):
            errs.append("approved_horizons entries must be non-empty strings")
        if any(not isinstance(g, str) or not g.strip() for g in self.style_groups):
            errs.append("style_groups entries must be non-empty strings")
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
        if (
            not self.required_data_feeds
            or isinstance(self.required_data_feeds, (str, bytes))
            or any(not isinstance(f, str) or not f.strip() for f in self.required_data_feeds)
        ):
            errs.append("required_data_feeds must declare at least one non-empty feed")
        for _wname, _wval in (
            ("max_portfolio_weight", self.max_portfolio_weight),
            ("max_single_stock_weight", self.max_single_stock_weight),
            ("max_industry_weight", self.max_industry_weight),
        ):
            if (
                isinstance(_wval, bool)
                or not isinstance(_wval, (int, float))
                or not math.isfinite(float(_wval))
                or not (0.0 < float(_wval) <= 1.0)
            ):
                errs.append(f"{_wname} must be in (0, 1]")
        if (
            not isinstance(self.max_single_stock_weight, bool)
            and not isinstance(self.max_industry_weight, bool)
            and isinstance(self.max_single_stock_weight, (int, float))
            and isinstance(self.max_industry_weight, (int, float))
            and math.isfinite(float(self.max_single_stock_weight))
            and math.isfinite(float(self.max_industry_weight))
            and float(self.max_single_stock_weight) > float(self.max_industry_weight) + 1e-12
        ):
            errs.append(
                f"max_single_stock_weight ({self.max_single_stock_weight}) "
                f"must be <= max_industry_weight ({self.max_industry_weight})"
            )
        if self.signal_origin not in ALLOWED_SIGNAL_ORIGINS:
            errs.append(
                f"invalid signal_origin={self.signal_origin!r}; "
                f"allowed={ALLOWED_SIGNAL_ORIGINS}"
            )
        if self.signal_origin == "factor" and not self.factor_deps:
            errs.append("signal_origin='factor' requires non-empty factor_deps")
        seen_dep_ids: set[str] = set()
        for dep in self.factor_deps:
            errs.extend(dep.validate())
            if dep.factor_id in seen_dep_ids:
                errs.append(f"duplicate factor_deps entry: {dep.factor_id!r} ({dep.usage})")
            seen_dep_ids.add(dep.factor_id)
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


def _as_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"Expected string value, got boolean {val!r}")
    if not isinstance(val, str):
        raise ValueError(f"Expected string value, got {type(val).__name__} {val!r}")
    return val


def _parse_factor_deps(raw_deps: Any) -> tuple[FactorDependency, ...]:
    if not raw_deps:
        return ()
    if not isinstance(raw_deps, (list, tuple)):
        raise ValueError(f"factor_deps must be a list/tuple, got {type(raw_deps).__name__}")
    out: list[FactorDependency] = []
    for item in raw_deps:
        if isinstance(item, str):
            out.append(FactorDependency(factor_id=item, usage="primary"))
        elif isinstance(item, dict):
            out.append(
                FactorDependency(
                    factor_id=_as_str(item.get("factor_id"), ""),
                    usage=_as_str(item.get("usage"), "primary"),
                )
            )
        else:
            raise ValueError(
                f"factor_deps entries must be string or mapping, got {type(item).__name__}"
            )
    return tuple(out)


def _parse_tranche_divisor(td: Any) -> int | None:
    if td is None:
        return None
    if isinstance(td, bool):
        return td  # Preserve bool so PresetSpec.validate() rejects it explicitly
    if isinstance(td, float) and not td.is_integer():
        raise ValueError(f"tranche_divisor must be an integer, got float {td!r}")
    return int(td)


def _parse_float_field(raw: dict[str, Any], key: str, default: float) -> float:
    val = raw.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"{key} must be numeric, got bool {val!r}")
    return float(val)


def _normalize_param_value(val: Any) -> Any:
    if not isinstance(val, bool) and isinstance(val, numbers.Real) and not isinstance(val, numbers.Integral):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"preset params must not contain non-finite float {val!r}")
        return fval
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, dict):
        return {str(k): _normalize_param_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_normalize_param_value(v) for v in val]
    if isinstance(val, tuple):
        return [_normalize_param_value(v) for v in val]
    return val


def _require_params_dict(raw_params: Any, context: str) -> dict[str, Any]:
    if raw_params is None:
        return {}
    if not isinstance(raw_params, dict):
        raise ValueError(f"{context} params must be a mapping, got {type(raw_params).__name__}")
    return {str(k): _normalize_param_value(v) for k, v in raw_params.items()}


def _parse_presets(data: dict[str, Any]) -> tuple[PresetSpec, ...]:
    raw_presets = data.get("presets")
    top_td = data.get("tranche_divisor")
    if raw_presets is None:
        return (
            PresetSpec(
                name="default",
                params=_require_params_dict(data.get("params"), "default preset"),
                tranche_divisor=_parse_tranche_divisor(top_td),
                description="default preset",
            ),
        )
    out: list[PresetSpec] = []
    if isinstance(raw_presets, dict):
        for name, cfg in raw_presets.items():
            if cfg is None:
                cfg = {}
            if not isinstance(cfg, dict):
                raise ValueError(
                    f"preset[{name}] must be a mapping, got {type(cfg).__name__}"
                )
            td = cfg.get("tranche_divisor", top_td)
            raw_params = cfg["params"] if "params" in cfg else cfg
            out.append(
                PresetSpec(
                    name=_as_str(name, ""),
                    params=_require_params_dict(raw_params, f"preset[{name}]"),
                    tranche_divisor=_parse_tranche_divisor(td),
                    description=_as_str(cfg.get("description"), ""),
                )
            )
    elif isinstance(raw_presets, list):
        for idx, cfg in enumerate(raw_presets):
            if cfg is None:
                cfg = {}
            if not isinstance(cfg, dict):
                raise ValueError(
                    f"presets[{idx}] must be a mapping, got {type(cfg).__name__}"
                )
            td = cfg.get("tranche_divisor", top_td)
            out.append(
                PresetSpec(
                    name=_as_str(cfg.get("name"), ""),
                    params=_require_params_dict(cfg.get("params"), f"presets[{idx}]"),
                    tranche_divisor=_parse_tranche_divisor(td),
                    description=_as_str(cfg.get("description"), ""),
                )
            )
    else:
        raise ValueError(f"presets must be a mapping or list, got {type(raw_presets).__name__}")
    return tuple(out)


def _labels(value: Any, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if value is None or isinstance(value, (tuple, list)):
        return tuple(_as_str(x) for x in value) if value else default
    raise ValueError("Expected a label or sequence of labels")


def _benchmark(raw: dict[str, Any], feeds: list[Any] | tuple[Any, ...]) -> str:
    if raw.get("benchmark"):
        return _as_str(raw["benchmark"]).strip()
    signal = raw.get("signal_definition") or {}
    params = raw.get("parameters") or {}
    hints = " ".join(str(x).lower() for x in (
        raw.get("strategy_id"), signal.get("beta"),
        params.get("pool"), params.get("universe"), *feeds,
    ) if x)
    for name, tokens in (
        ("CSI1800", ("csi1800", "zz1800")),
        ("CSI800", ("csi800", "zz800", "000906")),
        ("000300.SH", ("csi300", "hs300", "000300")),
        ("000905.SH", ("csi500", "zz500", "000905")),
        ("000852.SH", ("csi1000", "zz1000", "000852")),
    ):
        if any(token in hints for token in tokens):
            return name
    return ""


def load_strategy_card(card_source: str | Path | dict[str, Any]) -> StrategyCard:
    if isinstance(card_source, (str, Path)):
        try:
            loaded = yaml.safe_load(Path(card_source).read_text(encoding="utf-8-sig"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML in StrategyCard: {exc}") from exc
        raw = {} if loaded is None else loaded
    elif isinstance(card_source, dict):
        raw = dict(card_source)
    else:
        raise TypeError(f"Unsupported card_source type: {type(card_source)!r}")

    if not isinstance(raw, dict):
        raise ValueError(f"StrategyCard root must be a mapping, got {type(raw).__name__}")

    raw_feeds = raw.get("required_data_feeds")
    if raw_feeds is None:
        feeds: list[Any] | tuple[Any, ...] = []
    elif isinstance(raw_feeds, (list, tuple)):
        feeds = raw_feeds
    else:
        raise ValueError(f"required_data_feeds must be a list/tuple, got {type(raw_feeds).__name__}")
    raw_sig_def = raw.get("signal_definition")
    if raw_sig_def is None:
        sig_def: dict[str, Any] = {}
    elif isinstance(raw_sig_def, dict):
        sig_def = raw_sig_def
    else:
        raise ValueError(
            f"signal_definition must be a mapping, got {type(raw_sig_def).__name__}"
        )
    raw_sem = (
        _as_str(raw.get("signal_semantics"), "")
        or _as_str(sig_def.get("signal_semantics"), "")
        or "auto"
    )
    signal_semantics = raw_sem.strip().lower()
    params = raw.get("parameters") or {}
    if not isinstance(params, dict):
        raise ValueError("parameters must be a mapping")
    hold = raw.get("hold_days")
    if hold is None:
        hold = sig_def.get("hold_days", params.get("hold_days"))
    if hold is not None and (isinstance(hold, bool) or isinstance(hold, float) and not hold.is_integer()):
        raise ValueError("hold_days must be a positive integer")

    return StrategyCard(
        strategy_id=_as_str(raw.get("strategy_id"), ""),
        track=_as_str(raw.get("track"), "low_freq"),
        rebalance_type=_as_str(raw.get("rebalance_type"), "periodic"),
        execution_timing=_as_str(raw.get("execution_timing"), "t_close_to_t1_vwap"),
        required_data_feeds=tuple(_as_str(f, "") for f in feeds),
        max_portfolio_weight=_parse_float_field(raw, "max_portfolio_weight", 0.25),
        max_single_stock_weight=_parse_float_field(raw, "max_single_stock_weight", 0.06),
        max_industry_weight=_parse_float_field(raw, "max_industry_weight", 0.20),
        signal_origin=_as_str(raw.get("signal_origin"), "factor"),
        factor_deps=_parse_factor_deps(raw.get("factor_deps")),
        presets=_parse_presets(raw),
        family_id=_as_str(raw.get("family_id"), ""),
        version=_as_str(raw.get("version"), "1.0.0"),
        description=_as_str(raw.get("description"), ""),
        benchmark=_benchmark(raw, feeds),
        hold_days=int(hold) if hold is not None else 1,
        qualified_functions=_labels(raw.get("qualified_functions"), ("RETURN",)),
        implementation_form=_as_str(raw.get("implementation_form"), "STANDALONE"),
        max_gross_capacity_cny=(
            _parse_float_field(raw, "max_gross_capacity_cny", 0.0)
            if raw.get("max_gross_capacity_cny") is not None else None
        ),
        style_groups=_labels(raw.get("style_groups")),
        approved_horizons=_labels(raw.get("approved_horizons"), ("5D", "20D")),
        signal_semantics=signal_semantics,
        raw=raw,
    )


def _normalize_weights_date_col(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        dt_s = pd.to_datetime(series, errors="coerce")
        if isinstance(dt_s.dtype, pd.DatetimeTZDtype):
            dt_s = dt_s.dt.tz_localize(None)
        return dt_s.dt.normalize()
    s_str = (
        series.astype("string")
        .str.strip()
        .str.replace(r"^(\d{8})\.0$", r"\1", regex=True)
        .str.replace(r"(?:[Zz]|[+-]\d{2}:?\d{2})$", "", regex=True)
    )
    is_ymd8 = s_str.str.fullmatch(r"\d{8}").fillna(False)
    if bool(is_ymd8.any()):
        out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
        out.loc[is_ymd8] = pd.to_datetime(s_str.loc[is_ymd8], format="%Y%m%d", errors="coerce")
        if bool((~is_ymd8).any()):
            out.loc[~is_ymd8] = pd.to_datetime(
                s_str.loc[~is_ymd8], errors="coerce", format="mixed"
            )
        return out.dt.normalize()
    return pd.to_datetime(s_str, errors="coerce", format="mixed").dt.normalize()


def validate_target_weights_frame(
    df: pd.DataFrame,
    *,
    max_single_stock_weight: float | None = None,
    max_total_weight: float = 1.0,
    valid_dates: Sequence[Any] | pd.Series | pd.Index | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    errs: list[str] = []
    if not isinstance(df, pd.DataFrame):
        return pd.DataFrame(columns=list(REQUIRED_WEIGHT_COLUMNS)), [
            f"builder must return pandas.DataFrame, got {type(df)!r}"
        ]
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        return df, [f"target weights frame contains duplicate columns: {dups}"]
    missing = [c for c in REQUIRED_WEIGHT_COLUMNS if c not in df.columns]
    if missing:
        errs.append(f"target weights frame missing required columns: {missing}")
        return df, errs
    out = df.copy()
    raw_sym = out["symbol"]
    if pd.api.types.is_bool_dtype(raw_sym) or (
        raw_sym.dtype == object
        and bool(raw_sym.map(lambda x: isinstance(x, bool)).any())
    ):
        errs.append("target weights contain boolean symbol values")
    if raw_sym.isna().any() or (raw_sym.astype(str).str.strip() == "").any():
        errs.append("target weights contain missing/empty symbol values")
    out["date"] = _normalize_weights_date_col(out["date"])
    if out["date"].isna().any():
        errs.append("target weights contain NaT/invalid date values")
    out["symbol"] = raw_sym.map(canonicalize_a_share_symbol)
    non_empty_syms = out["symbol"][out["symbol"] != ""]
    if not non_empty_syms.empty:
        bad_mask = ~non_empty_syms.str.fullmatch(CANONICAL_A_SHARE_SYMBOL_RE)
        if bool(bad_mask.any()):
            sample_bad = non_empty_syms[bad_mask].unique()[:3].tolist()
            errs.append(f"target weights contain invalid A-share symbol codes: {sample_bad}")
    if pd.api.types.is_bool_dtype(out["weight"]) or out["weight"].map(lambda x: isinstance(x, bool)).any():
        errs.append("target weights contain boolean values (expected float)")
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    if out["weight"].isna().any():
        errs.append("target weights contain NaN/non-numeric values")
    if np.isinf(out["weight"].fillna(0.0)).any():
        errs.append("target weights contain +/-inf values")
    if (out["weight"] < -1e-12).any():
        errs.append("long-only A-share target weights contain negative values")
    elif not pd.api.types.is_bool_dtype(out["weight"]):
        out["weight"] = out["weight"].astype(float).clip(lower=0.0)
    if len(out) == 0 or (out["weight"].abs().sum() == 0.0):
        errs.append("target weights are silently empty or all zero")
    if out.duplicated(subset=["date", "symbol"]).any():
        errs.append("target weights contain duplicate (date, symbol) rows")
    if (
        not out.empty
        and not out["weight"].isna().any()
        and not out["date"].isna().any()
        and not pd.api.types.is_bool_dtype(out["weight"])
    ):
        if max_single_stock_weight is not None:
            if (
                isinstance(max_single_stock_weight, bool)
                or not math.isfinite(float(max_single_stock_weight))
                or not (0.0 < float(max_single_stock_weight) <= 1.0)
            ):
                errs.append(f"invalid max_single_stock_weight={max_single_stock_weight!r}")
            elif (out["weight"] > float(max_single_stock_weight) + 1e-6).any():
                errs.append(
                    f"single-stock target weight exceeds max_single_stock_weight="
                    f"{float(max_single_stock_weight):.4f} (max={float(out['weight'].max()):.4f})"
                )
        daily_gross = out.groupby("date")["weight"].sum()
        if (daily_gross > float(max_total_weight) + 1e-6).any():
            errs.append(
                f"daily gross target weight exceeds {float(max_total_weight):.4f} "
                f"(max={float(daily_gross.max()):.4f})"
            )
    if valid_dates is not None and not out.empty and not out["date"].isna().any():
        valid_series = _normalize_weights_date_col(pd.Series(list(valid_dates))).dropna()
        valid_set = set(valid_series.tolist())
        bad_dates = sorted({d for d in out["date"].tolist() if d not in valid_set})
        if bad_dates:
            sample = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in bad_dates[:3]]
            errs.append(f"target weights contain non-trading/out-of-panel dates: {sample}")
    out = out.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    return out, errs


def compute_weights_sha256(df: pd.DataFrame) -> str:
    if df.empty:
        return hashlib.sha256(b"EMPTY").hexdigest()
    norm = df.loc[:, ["date", "symbol", "weight"]].copy()
    norm["date"] = _normalize_weights_date_col(norm["date"]).dt.strftime("%Y-%m-%d")
    norm["symbol"] = norm["symbol"].map(canonicalize_a_share_symbol)
    norm["weight"] = pd.to_numeric(norm["weight"], errors="coerce").round(8)
    norm = norm.sort_values(["date", "symbol", "weight"], kind="mergesort", na_position="last").reset_index(drop=True)
    h = hashlib.sha256()
    for row in norm.itertuples(index=False, name=None):
        w_val = 0.0 if abs(float(row[2])) < 1e-12 else float(row[2])
        h.update(f"{row[0]}|{row[1]}|{w_val:.8f}\n".encode())
    return h.hexdigest()

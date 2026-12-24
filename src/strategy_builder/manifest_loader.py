"""Read-only factor_manifest/1.0 & 1.1 loader & validator bridging factor-evaluation -> strategy-builder."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strategy_builder.contract import StrategyCard

ALLOWED_ROUTES = (
    "MAIN_POOL",
    "GATE_ONLY",
    "ENTRY_OVERLAY",
    "REGIME_SCOPED",
    "CONDITIONAL_REGIME",
)
ALLOWED_SCHEMA_VERSIONS = ("factor_manifest/1.0", "factor_manifest/1.1")


def compute_manifest_sha256(raw: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over manifest payload excluding manifest_sha256."""
    payload = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AdmittedFactorEntry:
    factor_id: str
    route: str
    direction: int
    best_horizon: int
    gate6_pass: bool = True
    valid_regime: str | None = None
    target_regimes: tuple[str, ...] = ()
    regime_affinity: int | None = None
    eval_window_days: int | None = None
    icir: float | None = None
    q_value: float | None = None
    gate7_retention: float | None = None


@dataclass(frozen=True)
class FactorManifest:
    schema_version: str
    factor_compute_commit: str
    factor_evaluation_commit: str
    generated_at: str
    factors: dict[str, AdmittedFactorEntry]
    manifest_sha256: str = ""
    eval_universe: str = ""
    source_repo: str = ""

    def get_direction(self, factor_id: str) -> int:
        if factor_id not in self.factors:
            raise KeyError(f"factor_id={factor_id!r} not in admitted_factors_manifest.json")
        return self.factors[factor_id].direction


@dataclass(frozen=True)
class ManifestValidationResult:
    passed: bool
    reasons: tuple[str, ...]
    manifest_commit: str | None = None


def _as_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"Expected string value, got boolean {val!r}")
    if not isinstance(val, str):
        raise ValueError(f"Expected string value, got {type(val).__name__} {val!r}")
    return val


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not val.is_integer():
        raise ValueError(f"Expected integer value, got non-integer float {val!r}")
    return int(val)


def _parse_direction(raw_dir: Any, fid: str) -> int:
    if isinstance(raw_dir, bool):
        raise ValueError(
            f"Manifest factor entry {fid!r} has invalid direction={raw_dir!r}; expected -1 or 1"
        )
    if isinstance(raw_dir, float) and not raw_dir.is_integer():
        raise ValueError(
            f"Manifest factor entry {fid!r} has invalid direction={raw_dir!r}; expected -1 or 1"
        )
    try:
        d = int(raw_dir)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Manifest factor entry {fid!r} has invalid direction={raw_dir!r}; expected -1 or 1"
        ) from exc
    if d not in (-1, 1):
        raise ValueError(
            f"Manifest factor entry {fid!r} has invalid direction={raw_dir!r}; expected -1 or 1"
        )
    return d


def _parse_eval_window(val: Any, fid: str) -> int | None:
    days = _opt_int(val)
    if days is not None and days < 1:
        raise ValueError(
            f"Manifest factor entry {fid!r} has invalid eval_window_days={val!r}; expected >= 1"
        )
    return days


def _parse_target_regimes(val: Any) -> tuple[str, ...]:
    if not val:
        return ()
    if isinstance(val, str):
        s = val.strip()
        return (s,) if s else ()
    if isinstance(val, (list, tuple)):
        out_r: list[str] = []
        for x in val:
            if x is None:
                continue
            if not isinstance(x, str):
                raise ValueError(
                    f"Invalid target_regimes item {x!r}; expected str, got {type(x).__name__}"
                )
            xs = x.strip()
            if xs:
                out_r.append(xs)
        return tuple(out_r)
    raise ValueError(f"Invalid target_regimes={val!r}; expected list/tuple of strings")


def load_factor_manifest(source: str | Path | dict[str, Any]) -> FactorManifest:
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    elif isinstance(source, dict):
        raw = source
    else:
        raise TypeError(f"Unsupported manifest source: {type(source)!r}")

    if not isinstance(raw, dict):
        raise ValueError(f"Manifest root must be a JSON object, got {type(raw).__name__}")

    schema_version = _as_str(raw.get("schema_version"), "factor_manifest/1.0")
    if schema_version not in ALLOWED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported manifest schema_version={schema_version!r}; "
            f"allowed={ALLOWED_SCHEMA_VERSIONS}"
        )

    declared_sha = _as_str(raw.get("manifest_sha256"), "")
    if declared_sha:
        actual_sha = compute_manifest_sha256(raw)
        if declared_sha != actual_sha:
            raise ValueError(
                f"Manifest tamper detected: manifest_sha256={declared_sha!r} != actual={actual_sha!r}"
            )

    raw_factors = raw.get("factors")
    if raw_factors is None:
        raw_factors = {}
    if not isinstance(raw_factors, dict):
        raise ValueError(f"Manifest 'factors' must be a dict, got {type(raw_factors).__name__}")

    factors: dict[str, AdmittedFactorEntry] = {}
    for fid, info in raw_factors.items():
        if not isinstance(fid, str) or not fid.strip():
            raise ValueError(f"Manifest factor_id must be a non-empty string, got {fid!r}")
        if not isinstance(info, dict):
            raise ValueError(f"Manifest factor entry {fid!r} must be a dict")
        direction = _parse_direction(info.get("direction", 1), str(fid))
        best_horizon = _opt_int(info.get("best_horizon", 20))
        if best_horizon is None or best_horizon < 1:
            raise ValueError(
                f"Manifest factor entry {fid!r} has invalid best_horizon={info.get('best_horizon')!r}"
            )
        raw_g6 = info.get("gate6_pass", True)
        if not isinstance(raw_g6, bool):
            raise ValueError(
                f"Manifest factor entry {fid!r} has non-boolean gate6_pass={raw_g6!r}"
            )
        route = _as_str(info.get("route"), "MAIN_POOL")
        if route not in ALLOWED_ROUTES:
            raise ValueError(
                f"Manifest factor entry {fid!r} has unsupported route={route!r}; "
                f"allowed={ALLOWED_ROUTES}"
            )
        factors[str(fid)] = AdmittedFactorEntry(
            factor_id=str(fid),
            route=route,
            direction=direction,
            best_horizon=best_horizon,
            gate6_pass=raw_g6,
            valid_regime=(
                _as_str(info["valid_regime"]) if info.get("valid_regime") is not None else None
            ),
            target_regimes=_parse_target_regimes(info.get("target_regimes")),
            regime_affinity=_opt_int(info.get("regime_affinity")),
            eval_window_days=_parse_eval_window(info.get("eval_window_days"), str(fid)),
            icir=_opt_float(info.get("icir")),
            q_value=_opt_float(info.get("q_value")),
            gate7_retention=_opt_float(info.get("gate7_retention")),
        )
    return FactorManifest(
        schema_version=schema_version,
        factor_compute_commit=_as_str(raw.get("factor_compute_commit"), ""),
        factor_evaluation_commit=_as_str(raw.get("factor_evaluation_commit"), ""),
        generated_at=_as_str(raw.get("generated_at"), ""),
        factors=factors,
        manifest_sha256=declared_sha,
        eval_universe=_as_str(raw.get("eval_universe"), ""),
        source_repo=_as_str(raw.get("source_repo"), ""),
    )


def validate_card_against_manifest(
    card: StrategyCard,
    manifest: FactorManifest | None,
) -> ManifestValidationResult:
    if card.signal_origin == "non_factor":
        return ManifestValidationResult(
            passed=True,
            reasons=(),
            manifest_commit=manifest.factor_evaluation_commit if manifest else None,
        )

    if manifest is None:
        return ManifestValidationResult(
            passed=False,
            reasons=(
                "signal_origin='factor' requires admitted_factors_manifest.json from factor-evaluation",
            ),
        )

    if not card.factor_deps:
        return ManifestValidationResult(
            passed=False,
            reasons=("signal_origin='factor' requires non-empty factor_deps",),
            manifest_commit=manifest.factor_evaluation_commit or manifest.factor_compute_commit,
        )

    reasons: list[str] = []
    for dep in card.factor_deps:
        entry = manifest.factors.get(dep.factor_id)
        if entry is None:
            reasons.append(
                f"factor_id={dep.factor_id!r} not found in admitted_factors_manifest.json"
            )
            continue
        if entry.route not in ALLOWED_ROUTES:
            reasons.append(f"factor_id={dep.factor_id!r} has invalid route={entry.route!r}")
            continue
        # Aligned with strategy-evaluation@0b84897:
        # MAIN_POOL (any usage) and any usage='primary' factor must pass Gate 6.
        if (entry.route == "MAIN_POOL" or dep.usage == "primary") and not entry.gate6_pass:
            reasons.append(f"factor_id={dep.factor_id!r} did not pass factor-evaluation Gate 6")
        if entry.route == "GATE_ONLY" and dep.usage == "primary":
            reasons.append(
                f"factor_id={dep.factor_id!r} is GATE_ONLY and cannot be used as usage='primary'"
            )
        if entry.route == "ENTRY_OVERLAY" and dep.usage == "primary":
            reasons.append(
                f"factor_id={dep.factor_id!r} is ENTRY_OVERLAY and cannot be used as usage='primary'"
            )

    return ManifestValidationResult(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        manifest_commit=manifest.factor_evaluation_commit or manifest.factor_compute_commit,
    )

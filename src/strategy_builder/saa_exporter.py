"""SAA-compliant zero-dependency strategy package exporter.

Converts a strategy-evaluation PASS strategy from `strategy-builder` into a
drop-in 3-file handover bundle that complies with `short-alpha-admission` (SAA)
extension and admission-evidence rules:

1. `extensions/src/short_alpha_admission_extensions/strategies/<strategy_id>.py`
   — Self-contained, zero external framework dependencies (stdlib + numpy/pandas/scipy).
2. `docs/evidence/admissions/<strategy_id>.json`
   — Structured SAA admission evidence manifest (schema 1.0).
3. `extensions/src/short_alpha_admission_extensions/profiles/<strategy_id>_profile.py`
   — Plug-in profile stub registered via `@register_profile` (never mutates central config.py).

Industrial-grade gates enforced on every production export:
- AST zero-external-dependency gate (pre- and post-render).
- Passport verdict == 'PASS' and preset in approved_presets.
- Strict logic_sha256 parity against `strategy-evaluation` v0.3.5 canonical CARD+AST hash
  (prevents editing strategy.py or card.yaml after obtaining a PASS passport).
- Passport expiration check (`expires_at >= now_utc`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import keyword
import math
import numbers
import pprint
import sys
import textwrap
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from strategy_builder.contract import PresetSpec, StrategyCard, load_strategy_card

ALLOWED_THIRD_PARTY_MODULES: frozenset[str] = frozenset({"numpy", "pandas", "scipy"})

FORBIDDEN_FRAMEWORK_MODULES: frozenset[str] = frozenset(
    {
        "strategy_builder",
        "strategy_evaluation",
        "factor_evaluation",
        "factor_compute",
        "quant_core",
        "qsearch",
        "short_alpha_admission",
        "short_alpha_admission_extensions",
        "akshare",
        "tushare",
        "importlib",
        "builtins",
        "runpy",
        "zipimport",
    }
)


@dataclass(frozen=True)
class SaaExportResult:
    """Paths and audit metadata for an exported SAA-compliant handover bundle."""

    strategy_id: str
    preset: str
    verdict: str
    logic_sha256: str
    weights_sha256: str | None
    strategy_module_path: Path
    evidence_json_path: Path
    profile_module_path: Path


def verify_zero_external_dependencies(source_code: str, filename: str = "<strategy>") -> list[str]:
    """Verify via AST that a strategy module only imports stdlib + numpy/pandas/scipy."""
    errors: list[str] = []
    stdlib: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset())
    allowed = stdlib | ALLOWED_THIRD_PARTY_MODULES | {"__future__"}

    source_code = source_code.lstrip("\ufeff")
    try:
        tree = ast.parse(source_code, filename=filename)
    except SyntaxError as exc:
        return [f"{filename}:{exc.lineno or 1}: syntax error: {exc.msg}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in FORBIDDEN_FRAMEWORK_MODULES or root_mod not in allowed:
                    errors.append(
                        f"{filename}:{node.lineno}: disallowed import {alias.name!r} for standalone SAA module"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append(
                    f"{filename}:{node.lineno}: relative import is disallowed in standalone SAA module"
                )
                continue
            if node.module:
                root_mod = node.module.split(".", 1)[0]
                if root_mod in FORBIDDEN_FRAMEWORK_MODULES or root_mod not in allowed:
                    errors.append(
                        f"{filename}:{node.lineno}: disallowed import from {node.module!r} for standalone SAA module"
                    )
        elif isinstance(node, ast.Call):
            fn = node.func
            call_name = ""
            if isinstance(fn, ast.Name):
                call_name = fn.id
            elif isinstance(fn, ast.Attribute):
                call_name = fn.attr
            if call_name == "__import__":
                errors.append(f"{filename}:{node.lineno}: dynamic __import__ call is disallowed in standalone SAA module")
            elif call_name in {"exec", "eval", "compile"} and (
                isinstance(fn, ast.Name)
                or (
                    isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in {"builtins", "__builtins__"}
                )
            ):
                errors.append(
                    f"{filename}:{node.lineno}: dynamic {call_name}() call is disallowed in standalone SAA module"
                )
            elif call_name == "import_module":
                target_arg = node.args[0] if node.args else None
                if target_arg is None:
                    for kw in node.keywords:
                        if kw.arg == "name":
                            target_arg = kw.value
                            break
                if isinstance(target_arg, ast.Constant) and isinstance(target_arg.value, str):
                    root_mod = target_arg.value.split(".", 1)[0]
                    if root_mod in FORBIDDEN_FRAMEWORK_MODULES or root_mod not in allowed:
                        errors.append(
                            f"{filename}:{node.lineno}: disallowed dynamic import {target_arg.value!r} for standalone SAA module"
                        )
                else:
                    errors.append(
                        f"{filename}:{node.lineno}: non-literal dynamic import_module call is disallowed in standalone SAA module"
                    )
    return errors


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove docstrings identically to strategy-evaluation v0.3.2."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return tree


def _card_to_canonical_dict(
    card: StrategyCard, *, include_signal_semantics: bool = True, legacy_v033: bool = False
) -> dict[str, Any]:
    """Match the evaluator's canonical card, retaining both legacy layouts."""
    payload: dict[str, Any] = {
        "strategy_id": card.strategy_id,
        "family_id": card.effective_family_id,
        "version": card.version,
        "track": card.track,
        "rebalance_type": card.rebalance_type,
        "execution_timing": card.execution_timing,
        "required_data_feeds": sorted(card.required_data_feeds),
        "max_portfolio_weight": round(float(card.max_portfolio_weight), 6),
        "max_single_stock_weight": round(float(card.max_single_stock_weight), 6),
        "max_industry_weight": round(float(card.max_industry_weight), 6),
        "signal_origin": card.signal_origin,
        "factor_deps": [
            {"factor_id": d.factor_id, "usage": d.usage}
            for d in sorted(card.factor_deps, key=lambda x: (x.factor_id, x.usage))
        ],
        "presets": [
            {
                "name": p.name,
                "tranche_divisor": p.tranche_divisor,
                "params": p.params,
            }
            for p in card.presets
        ],
    }
    if include_signal_semantics:
        payload["signal_semantics"] = card.signal_semantics
        if not legacy_v033:
            payload.update(
                hold_days=card.hold_days,
                benchmark=card.benchmark,
                qualified_functions=list(card.qualified_functions),
                implementation_form=card.implementation_form,
                max_gross_capacity_cny=(
                    round(card.max_gross_capacity_cny, 2)
                    if card.max_gross_capacity_cny is not None else None
                ),
                style_groups=sorted(card.style_groups),
                approved_horizons=list(card.approved_horizons),
            )
    return payload


def compute_logic_sha256_from_source(
    source_code: str,
    card: StrategyCard,
    *,
    entrypoint_name: str = "build_weights",
    include_signal_semantics: bool = True,
    legacy_v033: bool = False,
) -> str:
    """Compute the v0.3.5 digest by default, v0.3.2 when signal semantics are omitted."""
    h = hashlib.sha256()
    card_bytes = json.dumps(
        _card_to_canonical_dict(
            card, include_signal_semantics=include_signal_semantics, legacy_v033=legacy_v033
        ),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    h.update(b"CARD:")
    h.update(card_bytes)

    source_code = source_code.lstrip("\ufeff")
    mod_tree = ast.parse(source_code)
    matches: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
        node
        for node in mod_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entrypoint_name
    ]
    if not matches:
        raise ValueError(f"Entrypoint function {entrypoint_name!r} not found in strategy source")
    if len(matches) > 1:
        raise ValueError(
            f"Duplicate entrypoint function {entrypoint_name!r} found in strategy source ({len(matches)} definitions)"
        )
    if isinstance(matches[0], ast.AsyncFunctionDef):
        raise ValueError(f"Entrypoint function {entrypoint_name!r} must be synchronous def, not async def")
    fn_node = matches[0]

    lines = source_code.splitlines(keepends=True)
    first_line = fn_node.decorator_list[0].lineno if fn_node.decorator_list else fn_node.lineno
    start_line = first_line - 1
    end_line = fn_node.end_lineno if fn_node.end_lineno is not None else len(lines)
    fn_src = textwrap.dedent("".join(lines[start_line:end_line]))
    fn_tree = _strip_docstrings(ast.parse(fn_src))
    ast_dump = ast.dump(fn_tree, include_attributes=False)
    h.update(b"|AST:")
    h.update(ast_dump.encode("utf-8"))
    return h.hexdigest()


def _parse_iso_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _get_preset_result(passport: dict[str, Any], preset_name: str) -> dict[str, Any]:
    raw_all = passport.get("preset_results")
    if not isinstance(raw_all, dict):
        return {}
    entry = raw_all.get(preset_name)
    return entry if isinstance(entry, dict) else {}


def _sanitize_json_value(val: Any) -> Any:
    if not isinstance(val, bool) and isinstance(val, numbers.Real) and not isinstance(val, numbers.Integral):
        fval = float(val)
        return None if not math.isfinite(fval) else fval
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(content, encoding="utf-8", newline="\n")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _build_evidence_payload(
    *,
    card: StrategyCard,
    preset_obj: PresetSpec,
    passport: dict[str, Any],
    logic_sha256: str,
    data_window: str,
    trial_ledger_hash: str,
    reviewed_at: str,
) -> dict[str, Any]:
    preset_res = _get_preset_result(passport, preset_obj.name)
    raw_verdict = passport.get("verdict")
    if raw_verdict is not None and not isinstance(raw_verdict, str):
        raise ValueError(f"Passport verdict must be a string, got {type(raw_verdict).__name__}")
    verdict = "REJECT" if raw_verdict is None else raw_verdict
    return {
        "schema_version": "1.0",
        "strategy_id": card.strategy_id,
        "family_id": card.effective_family_id,
        "preset": preset_obj.name,
        "track_profile": f"{card.track}_from_strategy_builder",
        "admission_status": "ADMITTED" if verdict == "PASS" else "DRAFT_NOT_ADMITTED",
        "pit_contract_verified": verdict == "PASS",
        "data_window": data_window,
        "tranche_divisor": preset_obj.tranche_divisor or 1,
        "rebalance_type": card.rebalance_type,
        "execution_timing": card.execution_timing,
        "pure_alpha_gate": {
            "passed": preset_res.get("passed") is True,
            "excess_cagr_2x": preset_res.get("excess_cagr_2x"),
            "ann_turnover_1way": preset_res.get("ann_turnover_1way"),
            "nw_alpha_ann": preset_res.get("nw_alpha_ann"),
            "nw_tstat": preset_res.get("nw_tstat"),
            "pbo_cscv": preset_res.get("pbo_cscv"),
            "dsr": preset_res.get("dsr"),
        },
        "capital_tier_gate": {
            "fill_ratio_50w": preset_res.get("fill_ratio_50w"),
            "fill_ratio_100w": preset_res.get("fill_ratio_100w"),
        },
        "portfolio_orthogonality": {
            "scope": passport.get("orthogonality_scope", "incremental"),
            "bundle_version": passport.get("bundle_version", "standalone"),
            "max_corr": preset_res.get("max_corr"),
            "delta_sharpe_full": preset_res.get("delta_sharpe_full"),
            "delta_mdd_full": preset_res.get("delta_mdd_full"),
            "delta_sharpe_fpe": preset_res.get("delta_sharpe_fpe"),
            "recommended_weight_range": passport.get("recommended_weight_range", [0.0, 0.0]),
        },
        "has_risk_overlay": False,
        "ablation_evidence": {
            "required": False,
            "note": "Pure signal strategy from strategy-builder; no separate risk overlay attached.",
        },
        "upstream_passport": {
            "schema_version": passport.get("schema_version", "strategy_passport/1.0"),
            "mode": passport.get("mode", "entrypoint"),
            "verdict": verdict,
            "manifest_commit": passport.get("manifest_commit"),
            "trial_count": passport.get("trial_count"),
            "issued_at": passport.get("issued_at"),
            "expires_at": passport.get("expires_at"),
        },
        "logic_sha256": logic_sha256,
        "weights_sha256": preset_res.get("weights_sha256"),
        "trial_ledger_hash": trial_ledger_hash,
        "reviewed_at": reviewed_at,
    }


def _sanitize_docstring_value(val: str | None) -> str:
    if not val:
        return "N/A"
    cleaned = str(val).replace("\r", " ").replace("\n", " ").replace('"""', "").replace("'''", "")
    return cleaned.strip() or "N/A"


def _render_saa_strategy_module(
    *,
    card: StrategyCard,
    preset_obj: PresetSpec,
    source_code: str,
    logic_sha256: str,
    weights_sha256: str | None,
    passport_issued_at: str | None,
) -> str:
    header = (
        f'"""SAA-compliant standalone strategy exported from strategy-builder.\n\n'
        f"strategy_id: {card.strategy_id}\n"
        f"preset: {preset_obj.name}\n"
        f"track: {card.track}\n"
        f"tranche_divisor: {preset_obj.tranche_divisor or 1}\n"
        f"logic_sha256: {logic_sha256}\n"
        f"weights_sha256: {_sanitize_docstring_value(weights_sha256)}\n"
        f"passport_issued_at: {_sanitize_docstring_value(passport_issued_at)}\n"
        f'"""\n\n'
    )
    source_code = source_code.lstrip("\ufeff")
    lines = source_code.splitlines(keepends=True)
    tree = ast.parse(source_code)
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        doc_node = tree.body[0]
        start_idx = doc_node.lineno - 1
        end_idx = doc_node.end_lineno if doc_node.end_lineno is not None else doc_node.lineno
        shares_line = len(tree.body) > 1 and tree.body[1].lineno == end_idx
        if shares_line:
            body = source_code.lstrip()
        else:
            body = "".join(lines[:start_idx] + lines[end_idx:]).lstrip()
    else:
        body = source_code.lstrip()

    return (
        header
        + body.rstrip()
        + "\n\n"
        + f"SAA_STRATEGY_ID = {json.dumps(card.strategy_id)}\n"
        + f"SAA_APPROVED_PRESET = {json.dumps(preset_obj.name)}\n"
        + f"SAA_LOGIC_SHA256 = {json.dumps(logic_sha256)}\n"
    )


def _entry_model(card: StrategyCard) -> str:
    models = {"t_close_to_t1_open": "next_open", "t_close_to_t1_vwap": "next_vwap"}
    if card.execution_timing not in models:
        raise ValueError(f"No SAA daily execution model for {card.execution_timing!r}")
    return models[card.execution_timing]


def _render_saa_profile_stub(
    *, card: StrategyCard, preset_obj: PresetSpec, evidence_sha256: str = "", draft: bool = False
) -> str:
    profile_id = f"{card.strategy_id}_{preset_obj.name}"
    params_py = pprint.pformat(dict(preset_obj.params), indent=4, width=100, sort_dicts=True)
    pkg_name = "short_alpha_admission_extensions" + ".profile_registry"
    source = ', source="strategy-builder"' if evidence_sha256 else ""
    decorator = "" if draft else f"@register_profile({json.dumps(profile_id)}{source})\n"
    allocation = {
        "strategy_id": card.strategy_id, "version": card.version,
        "family_id": card.effective_family_id, "allocation": 0.0, "observe_when_zero": True,
    }
    strategies_py = pprint.pformat([allocation], width=68, sort_dicts=False).replace("\n", "\n        ")
    return (
        f'"""SAA observation profile for {card.strategy_id} ({preset_obj.name}).\n\n'
        "Drop into extensions/src/short_alpha_admission_extensions/profiles/.\n"
        "Never append ad-hoc strategies directly into central config.py.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        f"from {pkg_name} import register_profile\n\n\n"
        f"{decorator}"
        "def build_profile(project_root=None) -> dict[str, object]:\n"
        "    return {\n"
        f'        "strategies": {strategies_py},\n'
        f'        "execution": {{"default_entry": "{_entry_model(card)}"}},\n'
        f'        "evidence_sha256": {json.dumps(evidence_sha256)},\n'
        f'        "profile_id": {json.dumps(profile_id)},\n'
        f'        "strategy_id": {json.dumps(card.strategy_id)},\n'
        f'        "track": {json.dumps(card.track)},\n'
        f'        "preset": {json.dumps(preset_obj.name)},\n'
        f'        "tranche_divisor": {preset_obj.tranche_divisor or 1},\n'
        f'        "rebalance_type": {json.dumps(card.rebalance_type)},\n'
        f'        "execution_timing": {json.dumps(card.execution_timing)},\n'
        f'        "preset_params": {params_py},\n'
        f'        "evidence_path": {json.dumps(f"docs/evidence/admissions/{card.strategy_id}.json")},\n'
        "    }\n"
    )


def export_saa_package(
    *,
    strategy_path: str | Path,
    card_path: str | Path,
    passport_path: str | Path,
    output_dir: str | Path,
    preset: str | None = None,
    data_window: str = "unspecified",
    trial_ledger_hash: str = "unlinked",
    allow_draft: bool = False,
    verify_hash: bool = True,
    verify_expiry: bool = True,
    now_utc: datetime | None = None,
) -> SaaExportResult:
    """Export a strategy-builder strategy into a compliant 3-file SAA handover bundle."""
    if not isinstance(data_window, str) or not isinstance(trial_ledger_hash, str):
        raise ValueError("data_window and trial_ledger_hash must be strings")
    if not isinstance(output_dir, (str, Path)) or not str(output_dir).strip():
        raise ValueError(f"output_dir must be a non-empty path, got {output_dir!r}")
    strat_file = Path(strategy_path)
    source_code = strat_file.read_text(encoding="utf-8-sig")

    # 1. Zero-external-dependency AST gate
    dep_errors = verify_zero_external_dependencies(source_code, filename=str(strat_file))
    if dep_errors:
        raise ValueError("SAA zero-dependency check failed:\n" + "\n".join(dep_errors))

    # 2. Load & validate StrategyCard
    card = load_strategy_card(card_path)
    card_errors = card.validate()
    if card_errors:
        raise ValueError("Invalid StrategyCard:\n" + "\n".join(card_errors))
    if not card.strategy_id.isidentifier() or keyword.iskeyword(card.strategy_id):
        raise ValueError(
            f"Refusing SAA export: strategy_id={card.strategy_id!r} must be a valid "
            "non-keyword Python identifier for an importable SAA module filename"
        )

    # Legacy digests never covered the v0.3.5 fields. Do not let them authorize
    # a card carrying explicit new parameters (including nested hold periods).
    computed_logic_sha = compute_logic_sha256_from_source(source_code, card)
    legacy_allowed = not {
        "hold_days", "benchmark", "qualified_functions", "implementation_form",
        "max_gross_capacity_cny", "style_groups", "approved_horizons",
    }.intersection(card.raw) and card.hold_days == 1 and not card.benchmark

    # 4. Load & verify strategy-evaluation Passport
    passport = json.loads(Path(passport_path).read_text(encoding="utf-8-sig"))
    if not isinstance(passport, dict):
        raise ValueError(f"Passport JSON root must be an object, got {type(passport).__name__}")
    passport_sid = passport.get("strategy_id")
    if not allow_draft:
        if passport.get("schema_version", "strategy_passport/1.0") != "strategy_passport/1.0" or passport.get("mode", "entrypoint") != "entrypoint":
            raise ValueError("SAA export requires an entrypoint strategy passport")
        if not passport_sid or passport_sid != card.strategy_id:
            raise ValueError(
                f"Passport strategy_id={passport_sid!r} does not match card.strategy_id={card.strategy_id!r}"
            )
    elif passport_sid and passport_sid != card.strategy_id:
        raise ValueError(
            f"Passport strategy_id={passport_sid!r} does not match card.strategy_id={card.strategy_id!r}"
        )

    raw_verdict = passport.get("verdict")
    verdict = "REJECT" if raw_verdict is None else str(raw_verdict)
    raw_approved = passport.get("approved_presets")
    if raw_approved is None:
        approved_presets: list[str] = []
    elif isinstance(raw_approved, list):
        if not all(isinstance(x, str) for x in raw_approved):
            raise ValueError("Passport approved_presets entries must all be strings")
        approved_presets = list(raw_approved)
    else:
        raise ValueError(
            f"Passport approved_presets must be a list, got {type(raw_approved).__name__}"
        )

    if preset is None:
        preset = approved_presets[0] if approved_presets else card.presets[0].name
    preset_obj = card.get_preset(preset)

    now = now_utc or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    else:
        now = now.astimezone(UTC)

    if not allow_draft:
        if verdict != "PASS":
            raise ValueError(
                f"Refusing SAA export: passport verdict is {verdict!r} (must be 'PASS'). "
                "Pass allow_draft=True only for non-production dry-run inspection."
            )
        if preset not in approved_presets:
            raise ValueError(
                f"Refusing SAA export: preset {preset!r} is not in passport approved_presets={approved_presets}."
            )
        passport_sha = passport.get("logic_sha256")
        if verify_hash:
            if not isinstance(passport_sha, str) or not passport_sha.strip():
                raise ValueError(
                    "Refusing SAA export: passport missing required logic_sha256 (must be non-empty str). Re-run strategy-eval check."
                )
            accepted_shas = {computed_logic_sha}
            if legacy_allowed and passport_sha != computed_logic_sha:
                accepted_shas.add(compute_logic_sha256_from_source(source_code, card, legacy_v033=True))
                if card.signal_semantics == "auto":
                    accepted_shas.add(compute_logic_sha256_from_source(
                        source_code, card, include_signal_semantics=False
                    ))
            if passport_sha not in accepted_shas:
                raise ValueError(
                    f"Hash drift detected: live strategy+card logic_sha256={computed_logic_sha} "
                    f"does not match passport logic_sha256={passport_sha}. Re-run strategy-eval check."
                )
            computed_logic_sha = passport_sha
        expires_at = passport.get("expires_at")
        if verify_expiry:
            if not isinstance(expires_at, str) or not expires_at.strip():
                raise ValueError(
                    "Refusing SAA export: passport missing required expires_at (must be non-empty str). Re-run strategy-eval check."
                )
            exp_dt = _parse_iso_utc(expires_at)
            if now > exp_dt:
                raise ValueError(
                    f"Passport expired at {expires_at} (current UTC={now.isoformat()}). Re-run strategy-eval check."
                )

    raw_preset_results = passport.get("preset_results")
    if not allow_draft:
        if raw_preset_results is not None and not isinstance(raw_preset_results, dict):
            raise ValueError(
                f"Passport preset_results must be an object, got {type(raw_preset_results).__name__}"
            )
        if isinstance(raw_preset_results, dict) and preset_obj.name in raw_preset_results:
            raw_entry = raw_preset_results[preset_obj.name]
            if not isinstance(raw_entry, dict):
                raise ValueError(
                    f"Passport preset_results[{preset_obj.name!r}] must be an object, got {type(raw_entry).__name__}"
                )
            if "passed" in raw_entry and raw_entry.get("passed") is not True:
                raise ValueError(
                    f"Refusing SAA export: passport preset_results[{preset_obj.name!r}].passed is not True"
                )
    preset_res = _get_preset_result(passport, preset_obj.name)
    raw_weights_sha = preset_res.get("weights_sha256")
    if raw_weights_sha is not None and not isinstance(raw_weights_sha, str):
        raise ValueError(
            f"Passport preset_results[{preset_obj.name!r}].weights_sha256 must be str or null, "
            f"got {type(raw_weights_sha).__name__}"
        )
    weights_sha256: str | None = raw_weights_sha
    raw_issued_at = passport.get("issued_at")
    if now_utc is not None:
        reviewed_at = now.isoformat()
    elif isinstance(raw_issued_at, str) and raw_issued_at.strip():
        reviewed_at = raw_issued_at.strip()
    else:
        reviewed_at = "unspecified"

    out_root = Path(output_dir)
    strat_out = (
        out_root
        / "extensions"
        / "src"
        / "short_alpha_admission_extensions"
        / "strategies"
        / f"{card.strategy_id}.py"
    )
    profile_out = (
        out_root
        / "extensions"
        / "src"
        / "short_alpha_admission_extensions"
        / "profiles"
        / f"{card.strategy_id}_profile.py"
    )
    evidence_out = out_root / "docs" / "evidence" / "admissions" / f"{card.strategy_id}.json"

    rendered_strat = _render_saa_strategy_module(
        card=card,
        preset_obj=preset_obj,
        source_code=source_code,
        logic_sha256=computed_logic_sha,
        weights_sha256=weights_sha256,
        passport_issued_at=passport.get("issued_at"),
    )
    post_errors = verify_zero_external_dependencies(rendered_strat, filename=str(strat_out))
    if post_errors:
        raise RuntimeError("Rendered SAA strategy failed AST gate:\n" + "\n".join(post_errors))

    evidence_payload = _build_evidence_payload(
        card=card,
        preset_obj=preset_obj,
        passport=passport,
        logic_sha256=computed_logic_sha,
        data_window=data_window,
        trial_ledger_hash=trial_ledger_hash,
        reviewed_at=reviewed_at,
    )
    # The evidence JSON is also the SAA runtime card (JSON is a YAML subset).
    # Pin the emitted bytes, not just the original entrypoint function.
    daily_aliases = {"daily_ohlcv", "fulla_daily", "stock_daily"}
    feeds = ["stock_daily", *sorted(set(card.required_data_feeds) - daily_aliases)]
    evidence_payload.update(
        version=card.version,
        strategy_card=_card_to_canonical_dict(card),
        signal_definition={"hold_days": card.hold_days},
        execution={"entry_model": _entry_model(card)},
        handover_schema="builder_observation/1.0",
        risk_budget={
            "max_portfolio_weight": card.max_portfolio_weight,
            "max_single_name_weight": card.max_single_stock_weight,
            "max_industry_weight": card.max_industry_weight,
        },
        data={"sources": [
            {"logical_name": feed}
            for feed in feeds
        ]},
        module_sha256=hashlib.sha256(rendered_strat.encode("utf-8")).hexdigest(),
    )
    draft = allow_draft or not verify_hash or not verify_expiry
    if draft:
        evidence_payload["admission_status"] = "DRAFT_NOT_ADMITTED"
        evidence_payload["pit_contract_verified"] = False
    rendered_evidence = (
        json.dumps(
            _sanitize_json_value(evidence_payload),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    rendered_profile = _render_saa_profile_stub(
        card=card, preset_obj=preset_obj, draft=draft,
        evidence_sha256=hashlib.sha256(rendered_evidence.encode("utf-8")).hexdigest(),
    )
    try:
        ast.parse(rendered_profile, filename=str(profile_out))
    except SyntaxError as exc:
        raise RuntimeError(f"Rendered SAA profile failed AST gate: {exc}") from exc
    strat_out.parent.mkdir(parents=True, exist_ok=True)
    profile_out.parent.mkdir(parents=True, exist_ok=True)
    evidence_out.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(strat_out, rendered_strat)
    _atomic_write_text(profile_out, rendered_profile)
    _atomic_write_text(evidence_out, rendered_evidence)

    return SaaExportResult(
        strategy_id=card.strategy_id,
        preset=preset_obj.name,
        verdict=verdict,
        logic_sha256=computed_logic_sha,
        weights_sha256=weights_sha256,
        strategy_module_path=strat_out,
        evidence_json_path=evidence_out,
        profile_module_path=profile_out,
    )

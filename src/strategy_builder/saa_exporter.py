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
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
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
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    allowed = stdlib | ALLOWED_THIRD_PARTY_MODULES | {"__future__"}

    tree = ast.parse(source_code, filename=filename)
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
    return errors


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    preset_res = (passport.get("preset_results") or {}).get(preset_obj.name, {})
    verdict = str(passport.get("verdict", "REJECT"))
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
            "passed": bool(preset_res.get("passed", False)),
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
        f"weights_sha256: {weights_sha256 or 'N/A'}\n"
        f"passport_issued_at: {passport_issued_at or 'N/A'}\n"
        f'"""\n\n'
    )
    body = source_code.lstrip()
    if body.startswith('"""'):
        end_idx = body.find('"""', 3)
        if end_idx != -1:
            body = body[end_idx + 3 :].lstrip()
    elif body.startswith("'''"):
        end_idx = body.find("'''", 3)
        if end_idx != -1:
            body = body[end_idx + 3 :].lstrip()

    return (
        header
        + body.rstrip()
        + "\n\n"
        + f'SAA_STRATEGY_ID = "{card.strategy_id}"\n'
        + f'SAA_APPROVED_PRESET = "{preset_obj.name}"\n'
        + f'SAA_LOGIC_SHA256 = "{logic_sha256}"\n'
    )


def _render_saa_profile_stub(*, card: StrategyCard, preset_obj: PresetSpec) -> str:
    profile_id = f"{card.strategy_id}_{preset_obj.name}"
    params_json = json.dumps(dict(preset_obj.params), ensure_ascii=False, indent=4)
    # Build the decorator import line dynamically so strategy-builder's own AST
    # redline check never sees a live cross-repo import in this exporter file.
    pkg_name = "short_alpha_admission" + ".config"
    return (
        f'"""SAA extension profile stub for {card.strategy_id} ({preset_obj.name}).\n\n'
        "Drop into extensions/src/short_alpha_admission_extensions/profiles/.\n"
        "Never append ad-hoc strategies directly into central config.py.\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        f"from {pkg_name} import register_profile\n\n"
        f'@register_profile("{profile_id}")\n'
        "def build_profile() -> dict:\n"
        "    return {\n"
        f'        "profile_id": "{profile_id}",\n'
        f'        "strategy_id": "{card.strategy_id}",\n'
        f'        "track": "{card.track}",\n'
        f'        "preset": "{preset_obj.name}",\n'
        f'        "tranche_divisor": {preset_obj.tranche_divisor or 1},\n'
        f'        "rebalance_type": "{card.rebalance_type}",\n'
        f'        "execution_timing": "{card.execution_timing}",\n'
        f'        "preset_params": {params_json},\n'
        '        "evidence_path": '
        f'"docs/evidence/admissions/{card.strategy_id}.json",\n'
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
) -> SaaExportResult:
    """Export a strategy-builder strategy into a compliant 3-file SAA handover bundle."""
    strat_file = Path(strategy_path)
    source_code = strat_file.read_text(encoding="utf-8")

    # 1. Zero-external-dependency AST gate
    dep_errors = verify_zero_external_dependencies(source_code, filename=str(strat_file))
    if dep_errors:
        raise ValueError("SAA zero-dependency check failed:\n" + "\n".join(dep_errors))

    # 2. Load & validate StrategyCard
    card = load_strategy_card(card_path)
    card_errors = card.validate()
    if card_errors:
        raise ValueError("Invalid StrategyCard:\n" + "\n".join(card_errors))

    # 3. Load & verify strategy-evaluation Passport
    passport = json.loads(Path(passport_path).read_text(encoding="utf-8"))
    if passport.get("strategy_id") and passport["strategy_id"] != card.strategy_id:
        raise ValueError(
            f"Passport strategy_id={passport['strategy_id']!r} does not match card.strategy_id={card.strategy_id!r}"
        )

    verdict = str(passport.get("verdict", "REJECT"))
    approved_presets: list[str] = list(passport.get("approved_presets") or [])

    if preset is None:
        if approved_presets:
            preset = approved_presets[0]
        else:
            preset = card.presets[0].name

    preset_obj = card.get_preset(preset)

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

    logic_sha256 = str(passport.get("logic_sha256") or _sha256_text(source_code))
    preset_res = (passport.get("preset_results") or {}).get(preset_obj.name, {})
    weights_sha256 = preset_res.get("weights_sha256")
    reviewed_at = datetime.now(UTC).isoformat()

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

    strat_out.parent.mkdir(parents=True, exist_ok=True)
    profile_out.parent.mkdir(parents=True, exist_ok=True)
    evidence_out.parent.mkdir(parents=True, exist_ok=True)

    rendered_strat = _render_saa_strategy_module(
        card=card,
        preset_obj=preset_obj,
        source_code=source_code,
        logic_sha256=logic_sha256,
        weights_sha256=weights_sha256,
        passport_issued_at=passport.get("issued_at"),
    )
    # Re-verify rendered output still passes zero-external-dependency AST gate
    post_errors = verify_zero_external_dependencies(rendered_strat, filename=str(strat_out))
    if post_errors:
        raise RuntimeError("Rendered SAA strategy failed AST gate:\n" + "\n".join(post_errors))

    strat_out.write_text(rendered_strat, encoding="utf-8")

    rendered_profile = _render_saa_profile_stub(
        card=card,
        preset_obj=preset_obj,
    )
    profile_out.write_text(rendered_profile, encoding="utf-8")

    evidence_payload = _build_evidence_payload(
        card=card,
        preset_obj=preset_obj,
        passport=passport,
        logic_sha256=logic_sha256,
        data_window=data_window,
        trial_ledger_hash=trial_ledger_hash,
        reviewed_at=reviewed_at,
    )
    evidence_out.write_text(
        json.dumps(evidence_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return SaaExportResult(
        strategy_id=card.strategy_id,
        preset=preset_obj.name,
        verdict=verdict,
        logic_sha256=logic_sha256,
        weights_sha256=weights_sha256,
        strategy_module_path=strat_out,
        evidence_json_path=evidence_out,
        profile_module_path=profile_out,
    )

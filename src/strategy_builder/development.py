"""Source materialization, developer probes and trusted output validation."""

from __future__ import annotations

import ast
import inspect
import json
import keyword
from pathlib import Path
from typing import Any

import pandas as pd

from . import isolation, primitives
from .contract import (
    StrategyCard,
    compute_weights_sha256,
    load_strategy_card,
    validate_target_weights_frame,
)
from .inputs import KEYS, require
from .saa_exporter import compute_logic_sha256_from_source, verify_zero_external_dependencies
from .weight_exporter import export_target_weights

HELPERS = {
    name: fn
    for name, fn in inspect.getmembers(primitives, inspect.isfunction)
    if not name.startswith("_")
}
FORBIDDEN = {
    "open",
    "exec",
    "compile",
    "eval",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "vars",
    "breakpoint",
    "input",
    "load",
    "save",
    "dump",
    "loads",
    "memmap",
    "system",
    "popen",
    "query",
    "ctypes",
    "ctypeslib",
    "lib",
    "tofile",
    "fromfile",
    "to_pickle",
    "to_csv",
    "to_parquet",
    "to_excel",
    "to_sql",
    "to_json",
    "to_clipboard",
    "to_hdf",
    "to_feather",
    "to_xml",
    "to_html",
    "import_module",
}


def materialize(source: str) -> str:
    require(len(source.encode()) <= 131072, "source too large")
    tree = ast.parse(source)
    used: set[str] = set()
    functions = set()
    clean = []
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "strategy_builder.primitives"
            and not node.level
        ):
            require(
                all(a.name in HELPERS and not a.asname for a in node.names), "unsupported primitive"
            )
            used.update(a.name for a in node.names)
            continue
        if isinstance(node, ast.FunctionDef):
            require(
                not node.decorator_list and node.name not in functions,
                "decorator or duplicate function",
            )
            functions.add(node.name)
            if node.name == "build_weights":
                require(ast.unparse(node.args) == "ctx", "expected def build_weights(ctx)")
        elif not isinstance(node, (ast.Import, ast.ImportFrom)):
            require(
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str),
                "top-level code not allowed",
            )
        clean.append(node)
    require(
        "build_weights" in functions and not functions.intersection(used),
        "missing or ambiguous build_weights",
    )
    tree.body = clean
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            require(
                n in clean
                and not getattr(n, "level", 0)
                and all(m in {"math", "numpy", "pandas", "statistics", "__future__"} for m in names)
                and all(not a.name.startswith(("_", "*")) for a in n.names),
                "unsupported import",
            )
        if isinstance(n, (ast.Attribute, ast.Name)):
            token = n.attr if isinstance(n, ast.Attribute) else n.id
            require(
                not token.startswith(("__", "read_")) and token not in FORBIDDEN,
                f"forbidden operation {token}",
            )
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "shift":
            value = (
                n.args[0]
                if n.args
                else next((k.value for k in n.keywords if k.arg == "periods"), None)
            )
            require(
                not isinstance(value, ast.UnaryOp) or not isinstance(value.op, ast.USub),
                "future shift",
            )
    result = ast.unparse(tree) + "\n"
    if used:
        result += "\nimport math\nfrom collections.abc import Mapping, Sequence\n"
        if "apply_rank_buffer" in used:
            used.add("_dedupe_preserve_order")
        result += "\n".join(inspect.getsource(getattr(primitives, k)) for k in sorted(used))
    compile(result, "strategy.py", "exec")
    require(not verify_zero_external_dependencies(result), "nonportable dependencies")
    return result


def validate_card(path: Path, task: dict[str, Any]) -> StrategyCard:
    card = load_strategy_card(path)
    errors = card.validate()
    require(not errors, str(errors))
    require(
        card.strategy_id.isidentifier() and not keyword.iskeyword(card.strategy_id),
        "invalid strategy_id",
    )
    require(card.effective_family_id == task["family_id"], "family changed")
    require(card.signal_semantics != "auto", "specify signal_semantics")
    require(
        card.execution_timing in {"t_close_to_t1_open", "t_close_to_t1_vwap"}, "unsupported timing"
    )
    require(card.benchmark in {"", "EW_FullA", "EQUAL_WEIGHT"}, "flat panel requires EW_FullA")
    require(task["mode"] != "COMPOSE" or card.signal_origin == "factor", "COMPOSE requires factors")
    for key, value in task["constraints"].items():
        if key in {"max_positions", "max_gross_weight"}:
            continue
        actual = getattr(card, key)
        require(actual <= value if key.startswith("max_") else actual == value, f"constraint {key}")
    return card


def check_output(
    rows: list, block: pd.DataFrame, card: StrategyCard, limits: dict, allow_cash: bool = False
) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["date", "symbol", "weight"])
    norm, errors = validate_target_weights_frame(
        frame,
        max_single_stock_weight=card.max_single_stock_weight,
        max_total_weight=limits.get("max_gross_weight", 1.0),
    )
    require(not norm.empty or allow_cash, "empty weights")
    require(allow_cash or (norm.weight > 0).any(), "no positive weights")
    if allow_cash:
        errors = [s for s in errors if "silently empty" not in s]
    require(not errors, str(errors))
    if norm.empty:
        return norm
    keys = block.set_index(KEYS)
    idx = pd.MultiIndex.from_frame(norm[KEYS])
    require(idx.isin(keys.index).all(), "outside market panel")
    selected = keys.loc[idx].reset_index()
    for name, expected in [("eligible", True), ("is_suspended", False)]:
        if name in selected:
            require(
                (selected[name].eq(expected).fillna(False) | (norm.weight == 0)).all(),
                f"invalid {name}",
            )
    if "max_positions" in limits:
        require(
            (norm.weight.gt(0).groupby(norm.date).sum() <= limits["max_positions"]).all(),
            "max_positions exceeded",
        )
    if card.max_industry_weight < 1:
        require("industry" in selected and selected.industry.notna().all(), "missing industry")
        totals = norm.weight.groupby([norm.date, selected.industry]).sum()
        require((totals <= card.max_industry_weight + 1e-6).all(), "industry limit exceeded")
    return norm


def develop(
    job: Path,
    panel: pd.DataFrame,
    card: StrategyCard,
    limits: dict,
    dest: Path,
    *,
    probe_factors: bool = True,
) -> dict:
    probes = ["base", "full", "shuffle", "prefix"]
    deps = card.factor_deps if probe_factors else ()
    for d in deps:
        col = d.factor_id + ("__oriented" if d.usage == "primary" else "")
        probes.extend(["factor:" + col, "zero:" + col])
    (job / "probes.json").write_text(json.dumps(probes), encoding="utf-8")
    isolation.invoke(job, ["test"])
    stats = {}
    days = sorted(panel.date.unique())
    cut = days[(len(days) - 1) * 2 // 3]
    for i, preset in enumerate(card.presets):
        outputs = []
        for j, name in enumerate(probes):
            block = panel if name != "prefix" else panel.loc[panel.date <= cut]
            rows = json.loads((job / f"output/{i}-{j}.json").read_bytes())
            outputs.append(check_output(rows, block, card, limits, j >= 3))
        base = outputs[0]
        hashes = list(map(compute_weights_sha256, outputs))
        require(
            hashes[0] == hashes[1] == hashes[2], "NON_DETERMINISTIC: check sorting, state or as_of"
        )
        require(
            hashes[3] == compute_weights_sha256(base.loc[base.date <= cut]), "FUTURE_DEPENDENCE"
        )
        for k, dep in enumerate(deps):
            require(
                any(h != hashes[0] for h in hashes[4 + k * 2 : 6 + k * 2]),
                f"FACTOR_UNPROVEN: {dep.factor_id} had no effect in both developer probes",
            )
        art = export_target_weights(
            base, strategy_id=card.strategy_id, preset_name=preset.name, output_dir=dest
        )
        stats[preset.name] = {
            "weights_sha256": art.weights_sha256,
            "rows": len(base),
            "signal_days": art.date_count,
            "max_gross": float(base.groupby("date").weight.sum().max()),
        }
    return {
        "presets": stats,
        "probes": probes,
        "logic_sha256": compute_logic_sha256_from_source(
            (job / "candidate.py").read_text(encoding="utf-8"), card
        ),
    }

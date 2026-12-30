"""Run native SE in a disposable job with owner-controlled artifacts."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from . import isolation
from .contract import compute_weights_sha256, load_strategy_card
from .development import develop, materialize
from .eval_bridge import build_strategy_eval_command
from .inputs import assemble, checksum, normalize, require
from .saa_exporter import (
    compute_logic_sha256_from_source,
    compute_passport_sha256,
    export_saa_package,
)
from .workspace import JSON, digest, fingerprints, read, snapshot, write


def report(w: Path, result: JSON) -> None:
    write(w / "result.json", result)
    if result["scope"] == "development":
        write(w / "feedback.json", result)
    lines = [
        "# 策略研究报告",
        "",
        f"策略 `{result['strategy_id']}`，评价范围 `{result['scope']}`，区间 `{result['window']}`。",
        f"候选 `{result['candidate_id']}`，基准 `{result['benchmark']}`，正交性范围 `{result['orthogonality_scope']}`。",
        f"SE 原生结论 **{result['verdict']}**。研究输出无交易授权。",
        "",
        result["proposal"]["hypothesis"],
        "",
        result["proposal"]["risk"],
        "",
        result["proposal"]["tests"],
        "",
        "## 预设结果",
        "",
        "| 预设 | 双倍成本超额年化 | 年化单边换手 | DSR | 原因 |",
        "|---|---:|---:|---:|---|",
    ]
    for preset, row in result["presets"].items():
        values = [
            "—" if result["blocked"] else str(row.get(k, "—"))
            for k in ("excess_cagr_2x", "ann_turnover_1way", "dsr")
        ]
        lines.append("| " + " | ".join([preset, *values, ", ".join(row["reasons"])]) + " |")
    lines.extend(["", "## SE 拒绝原因", "", *["- " + str(reason) for reason in result["reasons"]]])
    if "comparison" in result:
        lines.extend(["", "## 与父版本比较（候选减父版本）", ""])
        for name, values_by_metric in result["comparison"].items():
            lines.append(f"- {name}  {json.dumps(values_by_metric, ensure_ascii=False)}")
    lines.extend(
        ["", "## 后续处理", "", result["next_step"], "", f"证据目录 `{result['evidence']}`"]
    )
    (w / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(
    w: Path,
    folder: Path,
    dest: Path,
    df: pd.DataFrame,
    prior: bytes,
    bundle: Path | None,
    limits: dict,
    official: bool,
) -> JSON:
    ctx = w / "context"
    card = load_strategy_card(folder / "card.yaml")
    source = (folder / "strategy.py").read_text(encoding="utf-8")
    if not official:
        source = materialize(source)
    manifest = ctx / "fe.json"
    panel = assemble(df, card, manifest, read(ctx / "catalog.json"))
    require(card.benchmark in {"", "EW_FullA", "EQUAL_WEIGHT"}, "unsupported benchmark")
    require(
        {
            "open",
            "vwap",
            "adv20",
            "is_suspended",
            "is_limit_up",
            "is_limit_down",
            "industry",
            "close",
        }
        <= set(panel),
        "SE input missing execution fields",
    )
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp)
        (job / "candidate.py").write_text(source, encoding="utf-8")
        shutil.copyfile(folder / "card.yaml", job / "card.yaml")
        panel.to_parquet(job / "panel.parquet", index=False)
        if official:
            tested = develop(job, panel, card, limits, dest / "sb_weights", probe_factors=False)
            shutil.rmtree(job / "output")
            (job / "worker.log").unlink()
        if bundle:
            require(
                not any(p.is_symlink() for p in bundle.rglob("*")), "symlinks in reference bundle"
            )
            shutil.copytree(bundle, job / "reference")
        factors = card.signal_origin == "factor"
        if factors:
            shutil.copyfile(manifest, job / "fe.json")
        args = build_strategy_eval_command(
            entrypoint="candidate:build_weights",
            card_path="card.yaml",
            market_data_path="panel.parquet",
            factor_manifest="fe.json" if factors else None,
            ortho_scope="incremental" if bundle else "standalone_new_track",
            bundle_dir="reference" if bundle else None,
            output_dir="output",
            ledger_path="output/ledger.jsonl",
        )
        isolation.invoke(job, ["evaluate", *args[3:]], timeout=900, prior=prior)
        output = job / "output"
        pp = read(output / f"{card.strategy_id}_passport.json")
        require(
            pp["strategy_id"] == card.strategy_id
            and pp["mode"] == "entrypoint"
            and pp["family_id"] == card.effective_family_id
            and pp["version"] == card.version
            and pp["track"] == card.track
            and pp["logic_sha256"] == compute_logic_sha256_from_source(source, card)
            and pp["passport_sha256"] == compute_passport_sha256(pp)
            and pp["verdict"] in ("PASS", "REJECT"),
            "SE identity mismatch",
        )
        raw = (output / "ledger.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw[len(prior) :].splitlines()]
        require(
            raw.startswith(prior)
            and len(rows) == len(card.presets)
            and all(
                r["subject_id"] == card.strategy_id
                and r["family_id"] == card.effective_family_id
                and r["preset_or_profile"] == p.name
                for r, p in zip(rows, card.presets, strict=True)
            ),
            "SE ledger mismatch",
        )
        if official:
            for p in pp["approved_presets"]:
                require(
                    tested["presets"][p]["weights_sha256"]
                    == pp["preset_results"][p]["weights_sha256"],
                    "SB/SE weight mismatch",
                )
            shutil.copytree(output, dest / "native")
        else:
            # A development PASS must never leave a reusable admission document.
            dest.mkdir(parents=True, exist_ok=True)
            write(
                dest / "diagnostics.json",
                {
                    "scope": "development",
                    "preset_results": pp["preset_results"],
                    "verdict": pp["verdict"],
                },
            )
    return {
        "verdict": pp["verdict"],
        "presets": pp["preset_results"],
        "strategy_id": card.strategy_id,
        "reasons": pp["reasons"],
        "blocked": any(r["meta"].get("gate1_fail_all") for r in rows),
        "approved_presets": pp["approved_presets"],
        "passport_sha256": pp["passport_sha256"],
        "benchmark": "EW_FullA",
        "orthogonality_scope": pp["orthogonality_scope"],
    }


def sealed(w: Path, freeze_id: str) -> JSON:
    folder = w / "frozen"
    receipt = read(folder / "manifest.json")
    require(
        digest(receipt) == freeze_id
        and fingerprints(w / "history") == receipt["history"]
        and receipt["input_id"] == digest(read(w / "control.json"))
        and all(checksum(folder / name) == sha for name, sha in receipt["files"].items()),
        "frozen candidate changed",
    )
    return receipt


def verified_result(w: Path, freeze_id: str) -> JSON:
    receipt = sealed(w, freeze_id)
    dest = w / "evaluation"
    result = read(dest / "result.json")
    reservation = read(dest / "reservation.json")
    require(
        result["scope"] == "owner_review"
        and result["freeze_id"] == reservation["freeze_id"] == freeze_id
        and result["candidate_id"] == receipt["candidate_id"]
        and result["strategy_id"] == receipt["strategy_id"]
        and result["reservation_sha256"] == digest(reservation)
        and result["native_files"] == fingerprints(dest / "native"),
        "evaluation evidence changed",
    )
    pp = read(dest / "native" / (receipt["strategy_id"] + "_passport.json"))
    require(
        pp["passport_sha256"] == result["passport_sha256"] == compute_passport_sha256(pp)
        and pp["logic_sha256"] == receipt["logic_sha256"]
        and pp["preset_results"] == result["presets"]
        and pp["approved_presets"] == result["approved_presets"]
        and pp["verdict"] == result["verdict"],
        "passport mismatch",
    )
    return result


def handover(w: Path, freeze_id: str, preset: str, output_dir: Path) -> JSON:
    result = verified_result(w, freeze_id)
    require(
        result["verdict"] == "PASS" and preset in result["approved_presets"], "owner PASS required"
    )
    require(
        not output_dir.exists() and not output_dir.resolve().is_relative_to(w),
        "choose new external staging directory",
    )
    native = w / "evaluation/native"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "package"
        exported = export_saa_package(
            strategy_path=w / "frozen/strategy.py",
            card_path=w / "frozen/card.yaml",
            passport_path=native / (result["strategy_id"] + "_passport.json"),
            output_dir=staged,
            preset=preset,
            data_window=result["window"],
            trial_ledger_hash=checksum(native / "ledger.jsonl"),
        )
        staged.rename(output_dir)
    return dict(
        freeze_id=freeze_id,
        preset=exported.preset,
        files=fingerprints(output_dir),
        admission_authorized=False,
    )


def compare_presets(result: JSON) -> JSON:
    parent = result["parent"]
    if result["blocked"] or parent["blocked"]:
        return {}
    return {
        name: {
            key: row[key] - parent["presets"][name][key]
            for key in ("excess_cagr_2x", "ann_turnover_1way", "dsr")
            if all(isinstance(r.get(key), (float, int)) for r in (row, parent["presets"][name]))
        }
        for name, row in result["presets"].items()
        if name in parent["presets"]
    }


def review(w: Path, task: JSON, args: Any) -> JSON:
    require(importlib.util.find_spec("strategy_evaluation"), "install strategy-evaluation 0.3.5")
    ctx = w / "context"
    official = args.command == "submit"
    if official:
        folder = w / "frozen"
        receipt = sealed(w, args.freeze_id)
        dest = w / "evaluation"
        if (dest / "result.json").exists():
            cached = verified_result(w, args.freeze_id)
            report(w, cached)
            return cached
        require(
            args.validation_data and args.ledger_path,
            "supply owner validation data and shared ledger",
        )
        require(
            not args.validation_data.resolve().is_relative_to(w), "use separate validation data"
        )
        require(not args.ledger_path.resolve().is_relative_to(w), "use separate ledger")
        require(not dest.exists(), "evaluation already reserved, inspect failure before continuing")
        with args.ledger_path.open("a+b") as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX)
            ledger.seek(0)
            prior = ledger.read()
            require(not prior or prior.endswith(b"\n"), "incomplete ledger")
            for line in prior.splitlines():
                require(isinstance(json.loads(line), dict), "invalid ledger")
            panel_sha = checksum(args.validation_data)
            df = normalize(pd.read_parquet(args.validation_data))
            require(checksum(args.validation_data) == panel_sha, "validation data changed")
            require(
                df.date.min() > pd.Timestamp(read(ctx / "catalog.json")["through"]),
                "overlapping window",
            )
            dest.mkdir()
            write(
                dest / "reservation.json",
                {
                    "freeze_id": args.freeze_id,
                    "panel": panel_sha,
                    "reference": fingerprints(args.bundle_dir) if args.bundle_dir else None,
                    "ledger_before": checksum(args.ledger_path),
                },
            )
            try:
                result = evaluate(
                    w, folder, dest, df, prior, args.bundle_dir, task["constraints"], True
                )
            except Exception as exc:
                write(
                    dest / "failure.json",
                    {"status": "FAILED", "reason": str(exc), "freeze_id": args.freeze_id},
                )
                raise
            sealed(w, args.freeze_id)
            ledger.write((dest / "native/ledger.jsonl").read_bytes()[len(prior) :])
            ledger.flush()
            os.fsync(ledger.fileno())
            result.update(
                freeze_id=args.freeze_id,
                native_files=fingerprints(dest / "native"),
                reservation_sha256=digest(read(dest / "reservation.json")),
            )
    else:
        require(not (w / "frozen").exists(), "already frozen")
        require(args.command != "compare" or task["mode"] == "REVISE", "compare requires parent")
        receipt, _, _ = snapshot(w, task)
        last = read(w / "feedback.json")
        require(
            last.get("candidate_id") == receipt["candidate_id"]
            and last.get("status") == "DEVELOPED",
            "run development first",
        )
        dest = w / "history/development" / last["attempt"] / "diagnosis"
        dest.mkdir()
        df = pd.read_parquet(ctx / "market.parquet")
        result = evaluate(
            w, w / "candidate", dest, df, b"", args.bundle_dir, task["constraints"], False
        )
        if args.command == "compare":
            result["parent"] = evaluate(
                w,
                w / "parent",
                dest / "parent",
                df,
                b"",
                args.bundle_dir,
                task["constraints"],
                False,
            )
            result["comparison"] = compare_presets(result)
    result.update(
        window=f"{df.date.min().date()}/{df.date.max().date()}",
        source_sha256=receipt["source_sha256"],
        scope="owner_review" if official else "development",
        candidate_id=receipt["candidate_id"],
        proposal=receipt["proposal"],
        evidence=str(dest.relative_to(w)),
        admission_authorized=False,
        next_step="开发诊断仅用于修改或冻结候选"
        if not official
        else "核对凭证、实际数据来源及交付一致性"
        if result["verdict"] == "PASS"
        else "保留失败证据，检查未通过项",
    )
    write(dest / "result.json", result)
    report(w, result)
    return result


def parity(w: Path, weights: Path, preset: str) -> JSON:
    result = verified_result(w, digest(read(w / "frozen/manifest.json")))
    require(preset in result["approved_presets"], "preset not approved")
    df = pd.read_parquet(weights)
    df = df.rename(
        columns={"signal_date": "date", "stock_code": "symbol", "target_weight": "weight"}
    )
    require(
        df.columns.is_unique and {"date", "symbol", "weight"} <= set(df), "invalid external weights"
    )
    expected = result["presets"][preset]["weights_sha256"]
    require(expected and compute_weights_sha256(df) == expected, "SAA signal mismatch")
    row = {"preset": preset, "weights_sha256": expected, "external_sha256": checksum(weights)}
    write(w / "evaluation/parity.json", row)
    return row

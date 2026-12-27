# strategy-builder (v2.4.0 — Frozen Zero-Strategy Infrastructure)

**Status**: `Frozen Infrastructure v2.4.0` (2026-12-24)  
**Role**: Pure L2a factor-to-strategy construction and export infrastructure bridging `quant-data-platform` (qdata v3.6/v3.7) + `factor-evaluation` (`factor_manifest/1.0` & `1.1`) → `strategy-evaluation` (v0.3.3+) → `short-alpha-admission` (`extensions/src/short_alpha_admission_extensions/`).

## Hard Architectural Boundaries (Frozen)

1. **Zero Strategies In-Repo (仓内零策略)**: `strategy-builder` holds **no** concrete strategies, research notebooks, or strategy templates (`research/`, `templates/`, `strategies/` are forbidden by CI and `doctor`).
2. **Construct & Export Only (只做构造导出)**: All new strategies live externally and are exported via `strategy-builder export-saa` into the **SAA extension package**:
   - `extensions/src/short_alpha_admission_extensions/strategies/<strategy_id>.py`
   - `extensions/src/short_alpha_admission_extensions/profiles/<strategy_id>_profile.py`
   - `docs/evidence/admissions/<strategy_id>.json`
3. **Code Freeze (代码不再增加)**: Feature-frozen as pure factor-to-strategy infrastructure (`src/strategy_builder/`). No new strategies or feature expansion; only strictly scoped bug/compatibility fixes.
4. **Strict Unidirectional Dependencies**: `src/strategy_builder/` never imports `short_alpha_admission`, `short_alpha_admission_extensions`, `factor_evaluation`, or `strategy_evaluation.{gates,execution,ledger,passport}`.

## Infrastructure Modules (`src/strategy_builder/`)

- `contract.py`: `StrategyCard`, `PresetSpec`, `StrategyContext`, canonical weight validation & SHA-256 hashing.
- `manifest_loader.py`: `factor_manifest/1.0` & `1.1` loader, SHA-256 tamper check, and `MAIN_POOL` / `GATE_ONLY` / `ENTRY_OVERLAY` route validation.
- `factor_bridge.py`: PIT-safe factor orientation and primary/gate/overlay column separation.
- `qdata_bridge.py`: Read-only `quant-data-platform` Parquet bridge (`stock_daily`, `adj_factor`, `etf_hist`) with partition pruning and symbol canonicalization.
- `primitives.py`: Reusable portfolio construction primitives (rank buffer, single/industry caps, tranche slot blending).
- `weight_exporter.py`: Deterministic ZSTD Parquet target-weights exporter (`date32[day]`).
- `eval_bridge.py`: Subprocess bridge to `strategy-evaluation` (`strategy-eval check`).
- `saa_exporter.py`: Zero-dependency AST gate, `logic_sha256` & passport expiry guard, and 3-file SAA extension package exporter.
- `cli.py`: `strategy-builder {validate, build, submit, export-saa, doctor}`.

## Quick Start & Verification

```bash
pip install -e ".[dev]"
ruff check src scripts tests
mypy src scripts
python scripts/check_docs.py
python scripts/check_infra_redlines.py
pytest --cov=strategy_builder --cov-fail-under=90
strategy-builder doctor --repo-root .
```

### Export a `PASS` Strategy into the SAA Extension Package

```bash
strategy-builder export-saa \
  --strategy path/to/strategy.py \
  --card path/to/card.yaml \
  --passport path/to/<strategy_id>_passport.json \
  --preset <approved_preset> \
  --output-dir path/to/short-alpha-admission
```

导出会核对评估器 v0.3.5 的策略卡字段、入口逻辑、获准预设和有效期。早期凭证只适用于不依赖新增字段的旧卡。请把策略模块、配置和证据 JSON 一起部署，JSON 放在 SAA 项目根目录下的 `docs/evidence/admissions/`。旧版导出包需要重新导出。

日线接入支持次日开盘和次日 VWAP。配置初始权重为零，只用于观察。正式分配仍走组合审批。草稿及关闭校验的导出不会注册。部署后可用 `ConfigCatalog.run_config` 和 `resolve_registry` 检查配置与策略。

## qdata v2

在项目环境执行 `python -m pip install -r requirements-qdata.txt`，安装与 `routine-lake-v2-r1` 一致的固定版本。
将 `QDATA_ROOT` 指向包含 `snapshots/CURRENT` 和 `canonical/` 的库根目录。可用 `QDATA_SNAPSHOT_ID` 固定具体快照，跨进程复现时请显式指定。发布指针或清单损坏时停止读取。
同一市场面板的行情和复权因子共用一个快照。财报查询需要 as_of 或 end_date。仅有旧 Parquet 目录时保留原入口。

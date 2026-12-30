# strategy-builder 3.0

SB 用于在仓库外生成、修改和验证 A 股日线策略。模型产出完整 Python 源码、策略卡和研究假设。SB 负责执行开发检查和冻结，正式评估由 strategy-evaluation 生成原生凭证。策略交付仍进入 SAA 的 short_alpha_admission_extensions 扩展包，初始分配为零。

**[从研究任务到模型生成、修复、评估与交付](docs/MODEL_DEVELOPMENT_GUIDE.md)**

| 任务 | 输入 | 核心检查 |
|---|---|---|
| NEW | 研究目标和开发面板 | 策略契约、时序、持仓约束 |
| REVISE | 父版本代码、策略卡和开发面板 | 保留家族及策略 ID、修改版本、同窗口对比 |
| COMPOSE | FE 清单和实际因子值 | 方向、用途、期限、扰动是否影响权重 |

### 使用边界

- 生成代码使用带 `--workspace` 的命令。保留原有文件模式供可信代码使用。文件模式会在当前 Python 进程中加载代码，禁止将未审查的模型源码交给它。
- 数据来自外部 Parquet 或固定的 quant-data-platform 发布快照。按需调用 factor-compute。读取 factor-evaluation 清单，不在 SB 重写 FE 或 SE 的判定。
- 开发诊断只用于迭代。负责人审核冻结文件，单独提供后续时间窗和共享试验账本。仅正式 PASS 可以通过工作区命令生成观察包。
- 仓库中禁止保存策略、研究目录和策略模板。测试使用合成数据。旧版架构说明保留在 [v2 历史文档](docs/ARCHITECTURE_V2.md)。

## Infrastructure Modules (`src/strategy_builder/`)

- `contract.py`: `StrategyCard`, `PresetSpec`, `StrategyContext`, canonical weight validation & SHA-256 hashing.
- `manifest_loader.py`: `factor_manifest/1.0` & `1.1` loader, SHA-256 tamper check, and `MAIN_POOL` / `GATE_ONLY` / `ENTRY_OVERLAY` route validation.
- `factor_bridge.py`: PIT-safe factor orientation and primary/gate/overlay column separation.
- `qdata_bridge.py`: Read-only `quant-data-platform` Parquet bridge (`stock_daily`, `adj_factor`, `etf_hist`) with partition pruning and symbol canonicalization.
- `primitives.py`: Reusable portfolio construction primitives (rank buffer, single/industry caps, tranche slot blending).
- `weight_exporter.py`: Deterministic ZSTD Parquet target-weights exporter (`date32[day]`).
- `eval_bridge.py`: Subprocess bridge to `strategy-evaluation` (`strategy-eval check`).
- `saa_exporter.py`: Zero-dependency AST gate, `logic_sha256` & passport expiry guard, and 3-file SAA extension package exporter.
- `cli.py` and `commands.py` route trusted file commands and external workspace commands.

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

### Trusted file mode for an existing PASS passport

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

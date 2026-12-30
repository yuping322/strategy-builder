# SB 3.0 模型开发指南

本流程面向 A 股日线、收盘决策、次日开盘或 VWAP 执行。模型编写完整的 Python 权重函数。SB 不保存具体策略，不修改外部仓库，不下单。只开发一个候选时用 NEW，修改已有策略用 REVISE，用多个合格因子构建一个策略用 COMPOSE。多个策略之间的资金分配在本流程之外。

## 1. 准备独立环境

在 SB 仓库根目录执行。跨仓依赖使用已测试的具体提交，需要对应仓库的读取权限。仅做离线 Parquet 开发检查时，可以略过安装 requirements-workspace.txt。开始任务后保持环境不变，正式送评需要提前装好 SE。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]" -r requirements-workspace.txt
python -m pip check
strategy-builder doctor --repo-root .
```

运行候选需要独立虚拟环境以及 macOS 的 sandbox-exec 或 Linux 的 bubblewrap 和可用的用户命名空间。doctor 的 workspace_backend 表示可找到工具。用下列命令验证本机实际执行权限。普通测试只针对固定合成样例替换子进程启动方式，产品命令没有关闭隔离的参数。

```bash
SB_NATIVE_TEST=1 python -m pytest tests/test_workspace.py
```

虚拟环境及解释器目录对工作进程可读，请勿存放密钥、验证数据或其他敏感材料。跨仓依赖用常规安装。请勿把开发目录和外部依赖做成虚拟环境外的可编辑链接。macOS 和 Linux 的隔离机制不同。系统不允许隔离时命令失败。

## 2. 由负责人定义任务和输入

在仓库外准备 task.yaml。示例的持有期和上限均可按任务调整。策略卡的 max_portfolio_weight 描述组合层允许的分配，max_gross_weight 限制策略当天输出的总权重。

```yaml
schema_version: strategy_task/1.0
task_id: study_001
family_id: family_001
mode: NEW
objective: 按允许的行情字段提出一个可检验的选股假设，说明失效情形并给出可执行代码
constraints:
  hold_days: 20
  execution_timing: t_close_to_t1_vwap
  max_positions: 30
  max_single_stock_weight: 0.06
  max_industry_weight: 0.20
  max_gross_weight: 1.0
budget:
  generation_attempts: 5
  development_tests: 20
  official_evaluations: 1
```

还可限制 track、rebalance_type、signal_semantics 和 max_portfolio_weight。预算约束本工作区内 SB 发起或导入的生成次数、开发检查次数和一次正式评估。直接在外部编辑文件的次数无法计量。共享 SE 账本由负责人跨任务维护。

```bash
D="$HOME/sb-inputs"
W="$HOME/sb-runs/study_001"
strategy-builder init --workspace "$W" --task "$D/task.yaml" --market-data "$D/dev.parquet"
strategy-builder catalog data --workspace "$W"
strategy-builder catalog primitives --workspace "$W"
strategy-builder context --workspace "$W" > "$D/messages.json"
```

- 工作区必须是未创建的新目录。初始化会保存开发面板、字段清单、任务、父版本、模型说明和校验摘要。工作区禁止软链接和多重硬链接。更换输入或升级运行环境需要另建任务。
- 面板至少三个交易日，主键 date、symbol 唯一。date 使用本地交易日期，symbol 如 600000.SH。SE 还要求 open、close、vwap、adv20、is_suspended、is_limit_up、is_limit_down、industry。eligible 可选。提供 known_at 时必须带时区，且不晚于当日上海时间 15 点。未提供时负责人须确认所有列在决策时可见，排除未来收益、标签和未经登记的因子。面板本身的时点安全性无法通过截断测试证明。
- REVISE 增加 `--parent "$D/previous"`，该目录包含 strategy.py 和 card.yaml。使用可在工作区运行的原始策略，无需 SAA 包装。家族和策略 ID 保持不变，版本必须变更，代码或预设必须有变化。
- COMPOSE 增加 `--factor-manifest "$D/fe.json" --factor-data "$D/factors.parquet"`。FE 清单须包含有效 manifest_sha256。因子表按 date、symbol 与开发面板一一对应，每个因子列名等于 factor_id。也可以直接在开发面板提供原始因子列并只传清单。外部提供的因子须事先按可见时间对齐。
- 也可将 --market-data 替换为 `--qdata-root "$QDATA_ROOT" --snapshot "$SNAPSHOT" --start-date 2023-01-01 --end-date 2024-12-31`。使用已提交的具体快照。按需重复传入 `--factor "$FACTOR_ID"` 并指定 FE 清单。SB 调用 FC 严格模式，使用后复权、全量计算池，并额外滞后一个面板交易日。预留因子回看历史。检查行情桥对缺失 VWAP、涨跌停和行业字段的回退值，不能据此认定具备实盘数据质量。
- 查看 `catalog factors` 与 `catalog constraints`。primary 使用已按 FE 方向处理的 factor_id__oriented，持有期匹配 best_horizon。gate、overlay 使用原列名。条件因子依赖 regime，作用范围外置空。需要至少一个主因子，不能只拿门控构建 COMPOSE。

## 3. 模型生成与修复

推荐先用离线方式。将上一步导出的 messages.json 交给模型，完整回答保存为 answer.json。响应是 JSON 对象，strategy 是源码字符串，card 是策略卡对象，proposal 包含非空字符串 hypothesis、risk、tests。模型也可只返回 `{"stop":"缺少必要输入"}`。不使用 Markdown 围栏。字段和可用函数详见工作区的 MODEL_TASK.md。

```bash
strategy-builder generate --workspace "$W" --model offline --response "$D/answer.json" --test
strategy-builder feedback --workspace "$W"
strategy-builder context --workspace "$W" --repair > "$D/repair-messages.json"
```

可选的在线方式使用兼容 chat completions 的完整端点和 Bearer 凭据。通过环境变量 SB_ENDPOINT、SB_API_KEY 设置，端点仅允许 HTTPS 或本机回环 HTTP。响应须位于 choices[0].message.content。只有显式指定 --llm 才会发送请求。确认服务可接收研究目标、字段清单、父版本及修复时的候选源码和开发反馈。命令会将请求正文与模型回答写入私有历史，请勿在内容里放密钥。命令不主动上传面板文件或负责人评估结果。

```bash
strategy-builder generate --workspace "$W" --model "$MODEL" --llm --test --repairs 2
```

--repairs 允许首次生成后再修复 0 到 4 次，受任务总预算限制。显式 --repair 将上一轮反馈附到首次请求。STOP、预算耗尽或隔离不可用会中止本轮。没有通过最新开发检查时禁止直接冻结。

外部编码助手也可以只填写 candidate/strategy.py、candidate/card.yaml 和 candidate/proposal.json。此时手动执行以下命令。不要给模型整个工作区的写权限、负责人环境或共享账本权限。

```bash
strategy-builder inspect --workspace "$W"
strategy-builder run --workspace "$W" --stage development
strategy-builder diagnose --workspace "$W"
strategy-builder report --workspace "$W"
```

- inspect 和 validate 只检查候选结构、入口和可移植性。test、build 和 run 运行相同的开发检查，每次消耗一次开发预算。带 --test 的生成成功时已经完成这一步。
- 函数签名为 `def build_weights(ctx)`，读取 ctx.market_data、ctx.as_of、ctx.preset_params，返回只有 date、symbol、weight 的 DataFrame。按日期和股票稳定排序，拒绝重复或越界持仓。允许导入 pandas、numpy、math、statistics。按名称导入的 strategy_builder.primitives 公共函数会展开为独立源码。
- 每个预设检查完整窗口、空 as_of、乱序和历史前缀的一致性。对每个声明因子做截面反转及置零，两个探测都不改变输出则返回 FACTOR_UNPROVEN。原因可能是窗口内门控未触发，需要检查样本和机制。探测只证明观察到依赖，不能证明因果关系或盈利。
- diagnose 在开发集上调用 SE。REVISE 可改用 compare，同窗口对比父版本及候选，列出同名预设的双倍成本超额年化、换手和 DSR 差值。每次开发检查后选用一次。两者都可加 --bundle-dir 使用参考包做增量评估。未指定时用 standalone_new_track。当前面板入口使用 EW_FullA 等权基准。
- history/generation 保存请求、响应与改版差异。history/development 按尝试保存源码、权重、检查与诊断。feedback.json 仅用于开发。SE 诊断生成 result.json 与 report.md，开发诊断不保留可交付凭证。命令退出码 0 表示动作成功，STOP 和 REJECT 要看 status 或 verdict。输入、执行和校验错误返回 2。

## 4. 负责人冻结和送评

审核候选、研究假设、开发次数和来源后执行 freeze。比对 frozen/ 下展开后的源码和卡片，在工作区外记录命令返回的 freeze_id。这个摘要覆盖候选、任务环境与尝试历史。后续 submit 使用 frozen/，忽略 candidate/ 的后续改动。

```bash
strategy-builder freeze --workspace "$W"
# 将审核通过的 freeze_id 填入 FREEZE_ID。OWNER 指向独立的负责人目录。
strategy-builder submit --workspace "$W" --freeze-id "$FREEZE_ID" \
  --validation-data "$OWNER/later.parquet" --ledger-path "$OWNER/trials.jsonl"
strategy-builder report --workspace "$W"
```

正式面板必须完全晚于开发窗口，使用相同列集，包含同口径的原始因子。需要增量评估时显式传 --bundle-dir。正式评估执行确定性及约束检查、SE 原生 check、凭证和新增账本行校验，逐个核对获准预设的 SB 与 SE 权重。evaluation/ 保存预留记录、原生结果和负责人报告。已完成的同一冻结版本再次 submit 只校验并读取结果。预留后异常会停止，负责人检查 reservation.json、failure.json 和账本后处理，不自动重试消耗验证集。

工作区由可信负责人管理。摘要用于发现漂移，不是数字签名。操作系统隔离保护宿主文件，原生 SE 仍需在子进程内加载候选。提交前要人工审查候选及其依赖。对抗性代码、外部助手权限和跨工作区预算需由独立运行账户或隔离环境管理。请勿将整个工作区交给模型。

## 5. 仅对正式 PASS 进行观察包交付

选择 approved_presets 中的预设。输出必须是工作区外的新目录。校验原生证据和有效期后生成策略模块、零初始分配的配置及证据 JSON，不自动部署。由下游在相同窗口实际运行并导出信号，使用 parity 对齐 SE 权重摘要。

```bash
strategy-builder export-saa --workspace "$W" --freeze-id "$FREEZE_ID" \
  --preset "$PRESET" --output-dir "$OWNER/staged"
strategy-builder parity --workspace "$W" --preset "$PRESET" --weights "$OWNER/saa.parquet"
```

外部权重支持 date、symbol、weight 或 signal_date、stock_code、target_weight。parity 只核对已提供的实际文件，不会调用 SAA。尤其是因子策略，需要下游自行保证相同因子可见时点和列名。评估通过和权重一致均不代表交易授权。

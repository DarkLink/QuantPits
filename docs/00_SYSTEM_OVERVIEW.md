# QuantPits 量化交易系统总览

## 系统定位

基于 Qlib 的**各频次量化交易生产系统**（支持周频/日频），采用"多模型训练 → 组合优选 → 融合预测 → 订单生成"的流水线架构。

---

## 工作区 (Workspace) 架构

系统严格区分了 **Engine (代码)** 和 **Workspace (数据与配置)**，实现多实例并行：
- **Engine (`quantpits/`)**: 存放被全局共用的所有核心脚本（`scripts/`）、分析面板（`dashboard.py`）及系统文档（`docs/`）。
- **Workspace (`workspaces/` 下目录)**: 任何进行实盘交易或模拟的独立集合。包含了该实例独有的 `config/`、`data/`、`output/`，以及隔离的 MLflow 数据（新工作区默认为 `mlflow.db`，旧工作区兼容 `mlruns/`）。

**如何使用工作区？**
1. 创建新工作区：使用 `python quantpits/tools/init_workspace.py --source workspaces/A --target workspaces/B` 快速搭建。
2. 激活工作区：进入系统目录，`source workspaces/<你的工作区>/run_env.sh` 设置 `QLIB_WORKSPACE_DIR`。
3. 运行前校验配置：`python -m quantpits.tools.validate_workspace --workspace workspaces/Demo_Workspace --read-only` 会只读检查核心 workspace 配置、输出 normalized fingerprint 和 warning/error。
   MLflow 谱系可用 `python -m quantpits.tools.audit_mlflow_workspace --workspace workspaces/Demo_Workspace` 只读审计；若 backend 尚不存在，审计只报告 `tracking_backend_missing`，不会初始化数据库。首次真实 ensemble 执行仅在 safeguard/Qlib 初始化后创建一个 workspace-contained 的目标 experiment，plan/audit 永不创建。
4. (可选) 自定义数据源：在 `run_env.sh` 中取消注释 `QLIB_DATA_DIR` / `QLIB_REGION`，即可为该工作区指向不同的 Qlib 数据目录（默认 `~/.qlib/qlib_data/cn_data`、`cn`）。
5. 执行脚本：脚本会自动将所有的文件读写路由到当前激活的工作区内部。
   > [!IMPORTANT]
   > **运行时上下文**：支持 `--workspace` 的入口和 project/group 上下文使用显式 `WorkspaceContext`。
   > 新代码传递该上下文，避免在 import 时派生路径或切换进程 cwd。旧 `env` 入口解析已激活工作区，
   > 优先采用明确的 `MLFLOW_TRACKING_URI`；未指定时使用已有 `mlruns/`，其余默认 SQLite `mlflow.db`。
   > 显式构造上下文时应同时绑定预期 backend 和 provider。

---

多个实盘／paper 账户的只读总览使用 `python -m quantpits.scripts.compare_accounts`，不要求激活
workspace 或导入 `env`，也不初始化 Qlib／MLflow；组配置、财务口径和退出码见[账户对比指南](account_comparison.md)。

## 项目周期与 paper 主流程

已有实盘与多个 paper 账户的例行操作使用 [项目周期运行](project_cycle.md)：项目配置明确账户、
模型来源与信号绑定，本期 inputs 明确交割资料、paper 新计划 ID 和 HOLD/skip 选择。先用
`run_cycle plan` 核对日期与依赖，再执行 `run`；中断或部分失败后通过原项目的 `status`、`resume` 接续。

每个信号组每周期只做一次 predict-only 和融合，账户共享本期固定信号。周期同时协调实盘旧账、
paper 到期计划结算、逐交易日估值，以及新的实盘订单和 paper 计划。缺少券商资料只阻断依赖该实盘账户的
步骤，其它独立账户继续推进。已完成步骤沿原生 manifest、事务或 journal 核验采用。

新 paper 账户按 [独立 paper 周期](research_paper_weekly.md) 仅 bootstrap 一次；以后使用自身结算后的
现金和持仓续期，原计划的信号、费用及执行规则保持冻结。账户比较使用
[compare_accounts](account_comparison.md)，保存信号评估见项目周期的 `evaluate`。首训或重训按需在
训练入口独立执行；下面的单账户命令仍是各业务步骤的直接入口。

## 核心设计理念

生产账户估值与模型特征/回测价格属于不同用途边界。Post-Trade 使用显式 `account_valuation` provenance，并将市场日期、观察时间和账户生效日期分开记录；券商资产快照仅用于只读对账，不改变 settlement/order/trade 的权威边界。

本系统的每一步都是**可选、可组合**的。只有"预测"和"订单生成"是例行操作，其余步骤根据需要触发：

| 步骤 | 是否每次都做 | 说明 |
|------|:---:|------|
| ① 训练 | ⚠️ 至少一次 | 首次必须训练；后续仅在需要刷新模型时重训 |
| ② 预测 | ✅ 每次 | 可随训练一起产出，也可用已有模型单独预测 |
| ③ 组合搜索 | ❌ 偶尔 | 穷举+多维分析，选好的组合可持续使用一段时间 |
| ④ 融合预测 | ✅ 每次 | 支持多组合融合和对比，用选定组合生成最终融合信号 |
| ⑤ Post-Trade | ✅ 每次 | 处理上周期实盘数据,更新持仓和资金 |
| ⑥ 订单生成 | ✅ 每次 | 基于融合预测和当前持仓,输出买卖建议 + 多模型判断 |
| ⑦ 信号排名 | 可选 | 归一化分数生成 Top N 排名，适合分享 |
| ⑧ 深度分析 | 推荐每周 | 多 Agent 自动分析 + OOM-RL 反馈（从分析到自动执行） |
| ⑨ 反馈闭环 | 按需 | 执行 LLM Critic 产出的 ActionItem，Playground 验证后推广到生产 |

> [!IMPORTANT]
> 训练不必每周都做，但预测每次必须。组合搜索是"重资产"操作，选定的模型组合可以用很久。日常操作的最小闭环是：**预测 → 融合 → Post-Trade → 订单生成**。推荐每周运行一次深度分析以监控系统健康度并获取优化建议。

---

## 系统架构

Post-trade 使用统一 intake control plane，但保留三类证据的权威边界：settlement 负责现金/持仓状态，order 负责委托意图，trade 负责逐笔成交。默认 `prod_post_trade --scope all` 同时处理三类证据，避免执行分析缺少委托或成交日志；source fingerprint ledger 支持后到历史文件并阻止已摄取文件静默漂移。

账户状态提交使用 staged bytes、baseline/target fingerprint 与 durable journal 的本地可恢复事务；cashflow 只消费已处理日期，prod cursor 最后推进。execution ingestion 保持独立提交域，但 execution/state/classification 会进入同一个 RunManifest 和 OperatorLog 审计生命周期。

账户状态由纯 `Decimal` 状态引擎按完整批次计算，先核对成交数量和估值完整性，再以 cursor-last 顺序提交派生日志与 `prod_config.json`。`--dry-run` 执行同一套状态计算但不写文件；当前保证可重跑恢复，不宣称跨文件原子事务。

```mermaid
flowchart TB
    subgraph TRAIN["① 训练（按需）"]
        TP["static_train.py --full<br/>全量训练"]
        IT["static_train.py<br/>增量训练"]
    end

    subgraph ROLLING["⑨ 滚动训练（按需）"]
        RT["rolling_train.py<br/>冷启动/日常/预测"]
    end

    subgraph PREDICT["② 预测（每次）"]
        PO["static_train.py --predict-only<br/>仅预测"]
    end

    subgraph SEARCH["③ 组合搜索（偶尔）"]
        BF["brute_force_ensemble.py<br/>精确回测"]
        BFF["brute_force_fast.py<br/>快速筛选"]
        AE["analyze_ensembles.py<br/>多维分析+OOS验证"]
    end

    EC["ensemble_config.json<br/>组合配置（手动编辑）"]

    subgraph FUSION["④ 融合预测（每次·多组合）"]
        EF["ensemble_fusion.py<br/>--from-config-all / --combo"]
    end

    subgraph POSTTRADE["⑤ Post-Trade（每次）"]
        PT["prod_post_trade.py<br/>处理实盘"]
    end

    subgraph ORDERGEN["⑥ 订单生成（每次）"]
        OG["order_gen.py<br/>生成买卖单 + 多模型判断"]
    end

    subgraph SIGNAL["⑦ 信号排名（可选·分享用）"]
        SR["signal_ranking.py<br/>Top N 推荐指数"]
    end

    subgraph ANALYSIS["⑧ 综合分析（监控用）"]
        AN["run_analysis.py<br/>单模型/融合/风控全面审查"]
        DA["run_deep_analysis.py<br/>多 Agent 深度分析 + OOM-RL"]
        FB["run_feedback_loop.py<br/>ActionItem 执行 + 推广"]
    end

    REG["model_registry.yaml<br/>模型注册表"]
    LTR["latest_train_records.json<br/>训练记录"]
    LRR["latest_train_records.json<br/>统一训练记录<br/>(含 @rolling)"]
    PRED_REC["output/predictions/<br/>预测 Recorders"]
    ER["ensemble_records.json<br/>融合记录指针"]
    WC["prod_config.json<br/>持仓/现金"]
    AI["action_items_{date}.json<br/>OOM-RL ActionItems"]

    REG --> TRAIN
    REG --> PREDICT
    REG --> ROLLING
    TRAIN --> LTR
    PREDICT --> LTR
    ROLLING --> LRR
    LTR --> SEARCH
    LTR --> FUSION
    LRR -.->|--training-mode rolling| SEARCH
    LRR -.->|--training-mode rolling| FUSION
    BFF --> AE
    BF --> AE
    AE -.->|推荐组合 → 手动编辑| EC
    EC --> EF
    PREDICT --> PRED_REC
    PRED_REC -.->|--model 单模型| ORDERGEN
    PRED_REC --> AN
    EF --> ER
    ER --> ORDERGEN
    ER --> SR
    PT --> WC
    WC --> ORDERGEN
    WC -.->|daily_amount| AN
    LTR --> DA
    WC -.->|daily_amount| DA
    DA --> AI
    AI --> FB
    FB -.->|promote config| REG
```

---

## 典型运行场景

⚠️ **以下所有场景均需在系统根目录（`QuantPits`）下操作，并已提前激活对应的工作区。**
```bash
cd QuantPits
source workspaces/Demo_Workspace/run_env.sh
```

### 场景 A：完整生产例行流程（含训练）

适用于首次运行或需要刷新模型的周期。

```bash
# ① 全量训练（产出预测 + 训练记录）
python quantpits/scripts/static_train.py --full

# ③ 组合搜索找组合（可选，非常耗时）
python quantpits/scripts/brute_force_fast.py --max-combo-size 3

# ④ 融合预测（用选定组合）
python quantpits/scripts/ensemble_fusion.py \
  --models gru,linear_Alpha158,alstm_Alpha158

# ⑤ 处理上周实盘交易
python quantpits/scripts/prod_post_trade.py

# ⑥ 生成本周订单
python quantpits/scripts/order_gen.py
```

### 场景 B：常规流程（不重训，最小闭环）

适用于已有可用模型，数据更新后直接预测。**这是最常见的生产流程。**

```bash
# ② 用已有模型预测新数据
python quantpits/scripts/static_train.py --predict-only --all-enabled

# ④ 融合预测（多组合对比）
python quantpits/scripts/ensemble_fusion.py --from-config-all

# ⑤ 处理上周实盘交易
python quantpits/scripts/prod_post_trade.py

# ⑥ 生成本周订单
python quantpits/scripts/order_gen.py

# ⑦ 生成信号排名（可选，分享用）
python quantpits/scripts/signal_ranking.py --all-combos

# ⑧ 综合分析系统健康度（可选，监控用）
python quantpits/scripts/run_analysis.py \
  --models gru_Alpha158 transformer_Alpha360 TabNet_Alpha158 sfm_Alpha360
```

### 场景 C：融合效果不佳，回退重训

融合预测质量下降时，重训个别模型并重新评估。

```bash
# ① 增量训练某些模型
python quantpits/scripts/static_train.py --models gru,alstm_Alpha158

# ④ 用新模型重新融合
python quantpits/scripts/ensemble_fusion.py \
  --models gru,linear_Alpha158,alstm_Alpha158

# ⑤⑥ Post-Trade + 订单生成（同场景 B）
python quantpits/scripts/prod_post_trade.py
python quantpits/scripts/order_gen.py
```

### 场景 D：重新评估模型组合

定期或发现组合不合适时重新穷举。

```bash
# ② 用已有模型预测（或训练后自动产出）
python quantpits/scripts/static_train.py --predict-only --all-enabled

# ③ 快速穷举
python quantpits/scripts/brute_force_fast.py --max-combo-size 5

# ③ 对 Top 候选精确回测确认
python quantpits/scripts/brute_force_ensemble.py \
  --min-combo-size 3 --max-combo-size 3

# ④ 选新组合融合
python quantpits/scripts/ensemble_fusion.py \
  --models <新选定组合>

# ⑤⑥ 同上
```

### 场景 E：滚动训练（适应市场风格漂移）

当静态模型预测质量因市场风格变化而衰减时，使用滚动训练让模型持续适应。

```bash
# ⑨ 冷启动：首次滚动训练
python quantpits/scripts/rolling_train.py --cold-start --all-enabled

# ③④ 穷举 + 融合（使用滚动预测）
python quantpits/scripts/brute_force_fast.py --training-mode rolling

# ③④ 穷举 + 融合（使用滚动预测）
python quantpits/scripts/ensemble_fusion.py \
  --from-config --training-mode rolling

# ⑤⑥ Post-Trade + 订单生成（同其他场景）
```

> 日常运行只需：`python quantpits/scripts/rolling_train.py --all-enabled`（自动判断训练/预测）

### 场景 F：OOM-RL 闭环反馈流（Deep Analysis → 自动执行）

适用于每周分析后发现需要调参的场景。

```bash
# ⑧ 深度分析 + LLM Critic → 产出 ActionItems
python -m quantpits.scripts.run_deep_analysis --critic

# ⑨ 预览 Feedback Loop 将要执行的操作（含优先级排序）
python -m quantpits.scripts.run_feedback_loop \
    --action-items output/deep_analysis/action_items_$(date +%Y-%m-%d).json \
    --report-only

# ⑨ 在 Playground 沙箱中执行（挑高优先级模型）
python -m quantpits.scripts.run_feedback_loop \
    --action-items output/deep_analysis/action_items_$(date +%Y-%m-%d).json \
    --execute --max-duration-minutes 30

# ⑨ 验证通过后推广到生产
python -m quantpits.scripts.run_feedback_loop \
    --action-items output/deep_analysis/action_items_$(date +%Y-%m-%d).json \
    --promote

# ① 下次训练周期自动应用新配置
python -m quantpits.scripts.static_train --all-enabled
```

---

## 模块速查

### ① 训练模块

> 详见 [01_TRAINING_GUIDE.md](01_TRAINING_GUIDE.md)

| 脚本 | 用途 | 保存语义 |
|------|------|----------|
| `static_train.py --full` | 全量训练所有 enabled 模型 | **全量覆写** `latest_train_records.json` |
| `static_train.py` | 按名称/算法/标签等选择性训练 | **增量合并** `latest_train_records.json` |

- 模型通过 `config/model_registry.yaml` 统一注册管理
- 日期参数由 `config/model_config.json` 控制
- 回测策略参数（含基准、交易频率、资金量）由 `config/strategy_config.yaml` 控制
- typed static/CPCV 通过 `data/training_transactions/` 保存精确 preimage/postimage 与 receipt；legacy/rolling 备份仍可保留在 `data/history/`
- Training Record V2 以 `model_records[model@mode]` 保存每个模型的权威 experiment、recorder、
  operation、预测覆盖与 source lineage；旧 `models` 和顶层字段仅为兼容视图。
- 增量训练支持 `--resume`（断点续训）和 `--dry-run`（预览）

### ⑨ 滚动训练模块

> 详见 [30_ROLLING_TRAINING_GUIDE.md](30_ROLLING_TRAINING_GUIDE.md)

| 脚本 | 用途 | 保存语义 |
|------|------|----------|
| `rolling_train.py` | 滑动窗口训练 + 预测拼接 | **统一记录** `latest_train_records.json` |

- 与静态训练共存于同一个记录文件，使用 `model@rolling` 键格式存储
- 支持冷启动、日常模式（自动判断训练/预测）、仅预测、断点恢复
- 下游通过 `--training-mode rolling` 参数无缝切换数据源
- 配置文件：`config/rolling_config.yaml`（起点、训练年数、验证年数、步长）

### ② 预测模块

> 详见 [05_PREDICT_ONLY_GUIDE.md](05_PREDICT_ONLY_GUIDE.md)

| 脚本 | 用途 |
|------|------|
| `static_train.py --predict-only` | 用已有模型对新数据预测，不重训 |

- 从 `latest_train_records.json` 加载模型，创建新 Recorder 保存预测
- 支持与训练脚本相同的模型选择方式（按名称/算法/标签等）
- **增量合并**更新 `latest_train_records.json`，下游脚本无感知切换

### ③ 组合搜索模块

> 详见 [02_BRUTE_FORCE_GUIDE.md](02_BRUTE_FORCE_GUIDE.md)

| 脚本 | 用途 | 速度 |
|------|------|------|
| `brute_force_fast.py` | 向量化快速筛选 | ~0.001s/组合 |
| `brute_force_ensemble.py` | Qlib 完整回测 | ~5s/组合 |
| `analyze_ensembles.py` | IS 多维分析 + OOS 盲测验证 | 按需 |

- **推荐工作流**：先用快速版粗筛 → `analyze_ensembles.py` 多维分析并 OOS 验证 → 选定组合写入 `ensemble_config.json`
- 输出模型归因分析、风险收益散点图、层次聚类图等
- 产出物存储在每次运行独立子目录 `output/ensemble_runs/{script}_{date}/` 中，IS 与 OOS 分层存放
- 支持 `--resume` 断点续跑

### ④ 融合预测模块

> 详见 [03_ENSEMBLE_FUSION_GUIDE.md](03_ENSEMBLE_FUSION_GUIDE.md)

| 脚本 | 用途 |
|------|------|
| `ensemble_fusion.py` | 对选定模型组合进行融合+回测+风险分析 |

- 支持多组合融合：`--from-config-all` 一次运行所有 enabled combo，`--combo` 指定单个；disabled combo 需要显式研究 opt-in
- 融合执行严格验证 workspace 内的 MLflow 谱系、逐模型预测 freshness，以及声明/加载成员完全一致；不允许静默缩减组合
- 多组合模式生成跨组合对比表和净值对比图
- 权重模式：`equal`（等权）/ `icir_weighted` / `manual` / `dynamic`
- 输出融合预测到 Qlib Recorder 的 pred.pkl
- 配置文件：`config/ensemble_config.json`（多 combo 结构，兼容旧格式）

### ⑤ Post-Trade 模块

> 详见 [04_POST_TRADE_GUIDE.md](04_POST_TRADE_GUIDE.md)

| 脚本 | 用途 |
|------|------|
| `prod_post_trade.py` | 处理实盘交易数据，更新持仓和资金 |

- **完全独立**于训练/预测/融合模块
- 从交易软件导出文件(`.xlsx`)读取成交记录
- 支持按日期指定多次出入金（`config/cashflow.json`）
- 更新 `config/prod_config.json` 中的持仓和现金余额

### ⑥ 订单生成模块

> 详见 [06_ORDER_GEN_GUIDE.md](06_ORDER_GEN_GUIDE.md)

| 脚本 | 用途 |
|------|------|
| `order_gen.py` | 基于预测 + 当前持仓，生成买卖订单 CSV |

- 支持三种预测来源：ensemble 融合（默认）/ 单模型 / 自定义文件
- **多模型判断表**：自动加载所有 combo 和单一模型的预测，对每个标的生成 BUY/SELL/HOLD 判断
- 附带可视化脚本 `plot_model_opinions.py` 生成多模型排名折线图
- 依赖 `prod_config.json` 中的持仓和现金（来自 Post-Trade）
- TopK + DropN 策略决定买入/卖出/持有

### ⑦ 信号排名模块

> 详见 [07_SIGNAL_RANKING_GUIDE.md](07_SIGNAL_RANKING_GUIDE.md)

| 脚本 | 用途 |
|------|------|
| `signal_ranking.py` | 将融合分数归一化为推荐指数，生成 Top N 排名 |

- 归一化分数到 -100 ~ +100 的推荐指数
- 支持按 combo 组合生成（`--all-combos` / `--combo`）
- 独立于订单生成，适合分享给他人

### ⑧ 深度分析模块 (MAS + OOM-RL)

> 详见 [50_DEEP_ANALYSIS_GUIDE.md](50_DEEP_ANALYSIS_GUIDE.md)、[51_OOMRL_FEEDBACK_OVERVIEW.md](51_OOMRL_FEEDBACK_OVERVIEW.md)

| 脚本 | 用途 |
|------|------|
| `run_deep_analysis.py` | 多 Agent 盘后分析：7 个专业代理 × 多时间窗口 |
| `run_deep_analysis.py --critic` | **OOM-RL Phase 3** — LLM Critic 从分析结果生成可执行的 ActionItems |
| `run_feedback_loop.py` | **OOM-RL Phase 4** — Playground 沙箱执行 ActionItems，验证后推广到生产 |

- **Agent 系统**：Market Regime / Model Health / Ensemble Eval / Execution Quality / Portfolio Risk / Prediction Audit / Trade Pattern 七个代理
- **OOM-RL 反馈闭环**：Signal Extractor（规则层）→ LLM Critic（决策层）→ ActionItem（可执行建议）→ Feedback Loop（自动执行 + 验证 + 推广）
- **Playground 隔离**：所有实验在独立的 Playground 工作区中执行，不影响生产
- **优先级调度**：基于 Signal 严重度、置信度、训练耗时的自动排序
- **回退安全**：生产 workspace 是独立的 Git 仓库，可随时 `git checkout` 回退配置
- **审计完整**：每次 promote 生成 JSONL 审计记录 + 人类可读 Markdown 报告 + CHANGELOG.md 自动维护
- **反馈范围控制**：通过 `config/feedback_scope.json` 逐步放开 LLM 的干预范围

### ⑨ 反馈闭环模块

> 详见 [54_OOMRL_FEEDBACK_LOOP.md](54_OOMRL_FEEDBACK_LOOP.md)

| 脚本 | 用途 |
|------|------|
| `run_feedback_loop.py --report-only` | 预览模式：排序 + 预览，不执行 |
| `run_feedback_loop.py --execute` | 执行模式：Playground 中执行变更并验证 |
| `run_feedback_loop.py --promote` | 推广模式：将验证通过的配置推送到生产 |
| `run_feedback_loop.py --auto-promote` | 全自动推广（Phase 4 暂不实现） |

- 支持 `--models` / `--skip-models` 人工筛选模型
- 支持 `--max-duration-minutes` 时间预算控制
- 支持 `--dry-run` 预览适配器变更（不写文件）
- 支持 `--skip-retrain` 仅修改配置不重训

---

## 数据流向

```
┌─────────────────────────────────────────────────────────────────┐
│                      配置层                                      │
│  model_registry.yaml    model_config.json    prod_config.json    strategy_config.yaml    │
│  cashflow.json          ensemble_config.json                     │
└────────────┬──────────────────┬──────────────────┬──────────────┘
             │                  │                  │
             ▼                  ▼                  ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ 训练 / 预测      │  │ 实盘数据处理      │  │ 出入金            │
│ (train/predict)  │  │ (post-trade)     │  │ (cashflow.json)  │
└────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
         │                     │                     │
         ▼                     ▼                     ▼
  latest_train_records.json    prod_config.json (持仓/现金更新)
         │                             │
         ▼                             │
  ┌──────────────────┐                 │
  │ 组合搜索（可选）   │                 │
  │ brute_force_*.py │                 │
  │ analyze_*.py     │                 │
  └────────┬─────────┘                 │
           │ 推荐组合 → 手动写入         │
           ▼                           │
  ensemble_config.json                 │
           │                           │
           ▼                           │
  ┌──────────────────┐                 │
  │ 融合预测          │                 │
  │ ensemble_fusion  │                 │
  └────────┬─────────┘                 │
           │                           │
           ▼                           │
  ensemble_records.json                │
  (combo → recorder_id)                │
           │                           ▼
           ▼                           ▼
  ┌────────────────────────────────────────┐
  │ 订单生成                                │
  │ order_gen.py                           │
  │ 输入: ensemble_records + 持仓/现金      │
  │ 输出: buy/sell_suggestion_*.csv        │
  └────────────────────────────────────────┘
```

---

## 关键文件说明

### 配置文件 (`config/`)

| 文件 | 用途 | 相关模块 |
|------|------|----------|
| `model_registry.yaml` | 模型注册表：定义模型名、算法、数据集、标签 | 训练、预测 |
| `model_config.json` |环境与日期参数：训练窗口、滑动/固定模式、市场(market)、基准(benchmark) | 训练、预测、整体环境 |
| `strategy_config.yaml` | 策略参数：订单生成规则 (TopK等)，回测环境配置 | 订单生成、回测组合 |
| `prod_config.json` | 实盘与状态层：持仓、现金、处理时间 | Post-Trade、订单生成 |
| `cashflow.json` | 出入金记录：按日期的出入金 | Post-Trade |
| `ensemble_config.json` | 多组合融合配置：combo 定义、权重、default | 融合预测、订单生成、信号排名 |
| `ensemble_records.json` | 融合记录指针：combo→recorder_id 映射，default 标记 | 融合预测、订单生成、信号排名 |
| `rolling_config.yaml` | 滚动训练参数：起点、训练/验证年数、步长 | 滚动训练 |
| `workflow_config_*.yaml` | Qlib 工作流：各模型的训练配置 | 训练 |
| `feedback_scope.json` | OOM-RL 反馈范围控制：控制 LLM Critic 可干预的环节 | Deep Analysis, Feedback Loop |
| `hyperparam_bounds.json` | 超参边界与单次最大变更限制 | LLM Critic, Training Adapter |
| `llm_config.json` | LLM API 配置：模型、endpoint、密钥 | Deep Analysis, LLM Critic |
| `oos_config.json` | OOS 评估参数：排除周期 | Deep Analysis |
| `config/skills/` | LLM Critic 系统提示词（Markdown） | LLM Critic |

### 输出文件 (`output/`)

| 目录/文件 | 用途 |
|-----------|------|
| `(Qlib Recorders)` | 各模型和 ensemble 的预测结果（储存于 mlflow.db / mlruns） |
| `(Qlib Recorders)` | 滚动训练预测结果 |
| `ensemble_runs/` | 穷举搜索产出物：每次运行居一个独立子目录，内含 `is/`、`oos/`、`summary.md` |
| `ensemble/` | 融合配置、排行榜、图表、跨组合对比 |
| `ranking/` | 信号排名 Top N CSV |
| `model_opinions_*.csv/json` | 多模型 BUY/SELL/HOLD 判断表 |
| `model_opinions_*_linechart.png` | 多模型排名可视化折线图 |
| `buy/sell_suggestion_*.csv` | 买卖订单 |
| `model_performance_*.json` | 模型 IC/ICIR 指标 |
| `deep_analysis/` | Deep Analysis 和 OOM-RL 产出（action_items, feedback_report） |

### 运行状态 (`data/`)

| 文件 | 用途 |
|------|------|
| `history/` | 自动备份的历史文件 |
| `order_history/` | 历史订单建议、交易明细、交易软件导出表（由归档脚本管理） |
| `run_state.json` | static/CPCV Training State V3（锁与 CAS 保护）；Rolling 使用独立 state |
| `training_runs/<run_id>/` | static/CPCV 不可变 target evidence 与可恢复 closure 状态 |
| `rolling_state.json` / `rolling_state_cpcv.json` | legacy Rolling 进度；canonical readonly classifier 会 fail closed，V2 envelope 当前仅诊断、不写入 |
| `migrate_records.py` | （工具库）用于将旧的双文件记录系统升级为新的统一 `model@mode` 记录格式 |
| `trade_log_full.csv` | 累计交易日志（含买入和卖出） |
| `holding_log_full.csv` | 累计持仓日志 |
| `daily_amount_log_full.csv` | 每日资金汇总 |
| `training_history.jsonl` | 训练收敛日志（每次训练追加一条） |
| `operator_log.jsonl` | 操作审计日志（每次脚本运行追加一条） |
| `fusion_run_ledger.jsonl` | 融合运行分类账（每次回测追加一条） |
| `action_item_history.jsonl` | OOM-RL ActionItem 审计轨迹 |
| `promote_history.jsonl` | 配置推广审计记录 |
| `CHANGELOG.md` | 人类可读变更历史总览 |
| `promote_history/` | 每次 promote 的详细 Markdown 报告 |
| `config_history/` | 配置快照历史 |

### 归档目录 (`archive/`)

| 目录 | 用途 |
|------|------|
| `output/` | 历史输出文件（predictions、ensemble、brute_force 等的旧版本） |

---

## 文档索引

| 编号 | 文档 | 内容 |
|:---:|------|------|
| 00 | [本文档](00_SYSTEM_OVERVIEW.md) | 系统总览、架构、典型场景、模块速查 |
| 01 | [TRAINING_GUIDE](01_TRAINING_GUIDE.md) | 全量训练、增量训练、模型注册表管理 |
| 02 | [BRUTE_FORCE_GUIDE](02_BRUTE_FORCE_GUIDE.md) | 组合搜索组合回测（原版 + 快速版） |
| 03 | [ENSEMBLE_FUSION_GUIDE](03_ENSEMBLE_FUSION_GUIDE.md) | 模型融合预测、权重模式、回测 |
| 04 | [POST_TRADE_GUIDE](04_POST_TRADE_GUIDE.md) | 实盘交易数据处理、持仓/资金更新 |
| 05 | [PREDICT_ONLY_GUIDE](05_PREDICT_ONLY_GUIDE.md) | 仅预测（不重训）、更新训练记录 |
| 06 | [ORDER_GEN_GUIDE](06_ORDER_GEN_GUIDE.md) | 订单生成、买卖建议输出 |
| 07 | [SIGNAL_RANKING_GUIDE](07_SIGNAL_RANKING_GUIDE.md) | 信号排名 Top N 推荐 |
| 08 | [ANALYSIS_GUIDE](08_ANALYSIS_GUIDE.md) | 单模型质量、融合相关性、执行滑点成本及多维组合风险综合评测 |
| **30** | **[ROLLING_TRAINING_GUIDE](30_ROLLING_TRAINING_GUIDE.md)** | **滚动训练：时间窗口滑动训练、冷启动、断点恢复** |
| **50** | **[DEEP_ANALYSIS_GUIDE](50_DEEP_ANALYSIS_GUIDE.md)** | **多 Agent 深度分析 + OOM-RL LLM Critic** |
| **51** | **[OOMRL_OVERVIEW](51_OOMRL_FEEDBACK_OVERVIEW.md)** | **OOM-RL 闭环反馈系统概览** |
| **52** | **[OOMRL_DATA](52_OOMRL_DATA_INFRASTRUCTURE.md)** | **反馈数据基础设施** |
| **53** | **[OOMRL_CRITIC](53_OOMRL_CRITIC_GUIDE.md)** | **LLM Critic：Signal + ActionItem + Skills** |
| **54** | **[OOMRL_LOOP](54_OOMRL_FEEDBACK_LOOP.md)** | **反馈闭环执行：Playground + Adapter + Promote** |
| 70 | [WALKTHROUGH](70_WALKTHROUGH.md) | **端到端实战操作手册（从这里开始！）** |

---

## 共享工具模块

`quantpits/utils/` 目录提供所有脚本的公共能力，避免代码重复：

| 模块 | 用途 | 服务对象 |
|------|------|----------|
| `train_utils.py` | 日期计算、YAML 注入、模型注册表、记录合并、历史备份 | 训练、预测 |
| `predict_utils.py` | 预测数据加载/保存、Recorder 管理 | 预测、融合、穷举 |
| `config_loader.py` | Workspace 级配置加载 | 全局 |
| `config_contracts/` | Workspace 配置校验、normalize、fingerprint，供运行前检查和后续 plan/manifest 复用 | 全局 |
| `runtime/` | 通用 `CommandPlan` / `RunManifest` / plan renderer / manifest writer 运行时基础类型 | `ensemble_fusion`、`order_gen` 已接入 |
| `training/` | static/CPCV 的 plan、纯 recovery classifier、不可变 target evidence、workspace lease、State V3、可重试 publication/closure 与 service lifecycle | 训练、仅预测 |
| `rolling/` | Rolling canonical target/fold/window/run identity、version-aware 单次快照只读 state classifier、Prepared/Resolved plan 与 legacy adapter boundary | Rolling plan、诊断与 legacy execution gate |
| `order/` | Order command、prepared source、执行 service、纯 opinions 计算、原子 persistence 与 actual artifact ledger | 订单生成 |
| `portfolio/` | 共享持仓状态、预测与股票池解析、只读现金价观察 | Paper、账户比较、保存信号评估、项目周期 |
| `research/paper_replay.py` | 固定信号的连续 paper 回放，接续现金、持仓和每日估值 | 历史研究 |
| `ensemble/` | Ensemble fusion 的 service、I/O 与报告层：显式配置加载、workspace-bound 执行路径、plan/render、manifest、OperatorLog linkage、预测持久化、fusion ledger、correlation/LOO analytics、risk/leaderboard/chart report 与执行生命周期 | 融合 |
| `strategy.py` | 策略配置/回测策略构建 | 穷举、融合、分析 |
| `backtest_utils.py` | Qlib 回测执行与评估 | 穷举、融合、分析 |
| `env.py` | Qlib 初始化、工作目录管理、`set_root_dir()` 运行时工作区切换 | 全局 |
| `workspace.py` | 显式 `WorkspaceContext`、workspace 路径 helper、稳定 fingerprint helper | 全局 |
| `operator_log.py` | 操作审计日志：自动记录每次脚本运行 | 全局（7 个脚本已集成） |
| `ensemble_utils.py` | Ensemble 配置解析、combo 管理、记录加载 | 融合、信号排名、订单生成 |
| `search_utils.py` | 组合搜索共享逻辑：信号处理、回测核心、IS/OOS 切分、分组穷举 | 组合搜索(标准/快速)、最小熵搜索、组合分析 |
| `run_context.py` | 每次运行的输出路径管理，封装 IS/OOS 子目录结构 | 组合搜索、组合分析 |
| `fusion_engine.py` | 权重计算 (equal/icir/manual/dynamic)、信号融合 | 融合 |
| `backtest_report.py` | 详尽回测分析报告生成 (复用 PortfolioAnalyzer) | 融合 |

### Workspace 配置校验

| 脚本 | 用途 |
|------|------|
| `validate_workspace.py` | 只读校验 workspace 核心配置，输出结构化 warnings/errors 与 normalized fingerprints |

```bash
python -m quantpits.tools.validate_workspace --workspace workspaces/Demo_Workspace --read-only
python -m quantpits.tools.validate_workspace --workspace workspaces/Demo_Workspace --json
python -m quantpits.tools.validate_workspace --workspace workspaces/Demo_Workspace --strict
```

该命令不会写入 workspace。JSON 输出只包含路径、summary 和 fingerprint，不包含完整原始配置、持仓明细或现金明细。

### Runtime Plan / Manifest 基础设施

`quantpits/runtime/` 提供通用运行计划与运行清单 primitives；`ensemble_fusion.py` 已作为第一条生产命令接入，后续重资产命令可按同一模式逐步复用：

| 模块 | 用途 |
|------|------|
| `command.py` | `CommandPlan`、`CommandResult`、输入/输出/状态引用与步骤描述 |
| `ids.py` | 稳定格式的 `run_id` 生成 |
| `render.py` | 人类可读 dry-run plan 渲染与 public dict 输出 |
| `manifest.py` | `RunManifest`、`manifest_from_result()`、`write_run_manifest()` |

默认 manifest 写入位置为 `output/manifests/{command}/{run_id}.json`，仅在调用方显式调用 `write_run_manifest()` 时写入。Manifest/public dict 只记录路径、summary、fingerprint、records 等摘要，不包含完整 raw config。`ensemble_fusion.py` 真实执行默认会写入 `output/manifests/ensemble_fusion/<run_id>.json`；dry-run (`--explain-plan` / `--json-plan`) 不写任何 manifest。`ensemble_fusion.py` 的 plan 输出保持 workspace-relative，真实执行时才将相对输出路径解析到当前激活的 workspace。

`order_gen.py` 同样支持 `--explain-plan` / `--json-plan`：这两个模式只读取并校验 workspace 配置，不初始化 Qlib、不加载预测或价格、不写文件。`--dry-run` 是重计算预览，但连 OperatorLog 也不写。真实执行使用 prepared recorder/config snapshot，按实际非空结果原子写入订单与意见文件，默认写 `output/manifests/order_gen/<run_id>.json` 并关联 OperatorLog；`--no-manifest` 只关闭 manifest。Order 命令导入时不修改 cwd，manifest/public summary 不包含完整预测、持仓、订单行或 raw config。

`static_train.py` 与 `cv_train.py` 也采用共用的 plan-first command/service boundary。
`--explain-plan` / `--json-plan` 在 safeguard 和 Qlib/MLflow 初始化前返回，不写文件且不改变 cwd；
resume planning 会先要求新选择的有序 target key 与 State V3 完全一致，不匹配时不会进入运行时初始化；
真实执行只初始化一次 Qlib，并把精确日期、目标、source identity 与发布 baseline 绑定到
execution fingerprint。Workspace lease、Training State V3 与 publication intent/receipt 共同提供
并发保护和崩溃恢复；record 在 performance 之后替换，作为 current-pointer commit。Service 持有
目标循环、resume、promotion 和 actual-output manifest；full 不完整时不覆盖 current record，
incremental/predict-only 部分失败时只提交成功项但命令仍失败。Training Record V2 使用严格 schema 分派，ensemble 会再次核对 recorder 的
workspace/experiment/artifact 和实际预测覆盖。

`ensemble_fusion` 还提供独立的 typed command boundary：`quantpits/ensemble/command.py` 负责参数合同和 prepare/explain/execute 路由，`quantpits/ensemble/service.py` 负责执行生命周期，脚本层只负责 process exit semantics。Engine 层不会调用 `sys.exit()`，因此 notebook、scheduler、测试或其他 Python 流程可以复用 command runner，并自行处理结构化 outcome 与 typed domain error。

### 跨命令语义验证通道

开发者可运行 `make test-semantic`（等价于 `PYTHONDONTWRITEBYTECODE=1 python -m pytest tests/quantpits/semantic -q --tb=short --no-cov -p no:cacheprovider`）验证 Training/Rolling、Ensemble、Post-trade 与 Order 之间的身份、结果、持久化副作用和恢复守恒。独立 artifact observer 同时记录文件、空目录、symlink 与物理 containment，并在 test collection 导入测试模块及 production modules 之前建立 repository baseline，监测除 `.git` 和明确禁止读取的私有 `workspaces/` 之外的完整 repository tree；成功、输入失败与 publication failure 都由同一次真实 command/service 调用核对 manifest、OperatorLog 和 CLI 映射。该通道只使用 pytest 临时生成的 sanitized workspace 和确定性 fake 外部边界，不读取真实 workspace，不初始化真实 Qlib/MLflow，不需要网络、GPU，也不替代 owner 执行的全量测试或真实后端 smoke。

`OperatorLog` 兼容扩展了 `run_id`、`manifest_path`、`plan_fingerprint`、`transaction_id` 字段。`ensemble_fusion.py`、`order_gen.py` 和 post-trade 已将相关字段与运行清单关联；未使用 transaction 的命令保持 `null`。

### ⑧ 文件归档工具

| 脚本 | 用途 |
|------|------|
| `archive_dated_files.py` | 归档历史带日期文件，保留最新 N 个版本 |

- 自动扫描 `output/` 和 `data/` 中的带日期文件，按逻辑名分组
- 交易数据（订单建议、交易明细、xlsx）归档到 `data/order_history/`
- 输出文件旧版本归档到 `archive/output/`
- 支持 `--dry-run`、`--keep N`、`--include-notebooks`、`--cleanup-legacy`
- **常态化使用**：每个分析周期运行后执行 `python quantpits/tools/archive_dated_files.py` 即可


---

## 决策参考

### 什么时候需要重新训练？

- 模型预测质量明显下降（IC/ICIR 衰减）
- 市场风格发生重大转变
- 新增了模型需要首次训练
- 调参后需要验证效果

### 什么时候需要重新穷举？

- 新增或移除了模型
- 重训后模型预测特性大幅变化
- 当前组合连续多周表现不佳
- 定期审查（如每月一次）

### 什么时候需要运行 OOM-RL 反馈闭环？

- Deep Analysis 报告中有 `severe_underfitting` 或 `overfitting` 模型
- LLM Critic 产出了可执行的 ActionItems（`action_items_{date}.json` 非空）
- 希望自动化验证超参调整的效果（Playground 沙箱 + 回测对照）
- 需要人类可读的变更审计记录

### 日常最小操作是什么？

```bash
# 每周最小闭环（5 条命令，假设 workspace 已激活）
python quantpits/scripts/static_train.py --predict-only --all-enabled     # 预测
python quantpits/scripts/ensemble_fusion.py --from-config-all       # 融合
python quantpits/scripts/prod_post_trade.py                      # Post-Trade
python quantpits/scripts/order_gen.py                              # 生成订单
python -m quantpits.scripts.run_deep_analysis                      # 深度分析（推荐）
```

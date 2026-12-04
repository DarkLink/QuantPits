# 订单生成使用指南

## 概览

`scripts/order_gen.py` 用于基于融合/单模型预测生成买卖订单建议。

**本脚本是工作流的最后一步**，需要在有预测数据且处理完交易实际情况后运行。

**工作流位置**: 训练 → 组合搜索 → 融合回测 → Post-Trade → **订单生成（本步）**

| 脚本 | 用途 |
|------|------|
| `order_gen.py` | 基于预测结果 + 当前持仓，生成买卖订单 CSV |

---

## 快速开始

```bash
cd QuantPits

# 1. 使用 ensemble 融合预测（最常用）
python quantpits/scripts/order_gen.py

# 2. 使用单模型预测（不融合）
python quantpits/scripts/order_gen.py --model gru

# 3. 先预览，不写入文件
python quantpits/scripts/order_gen.py --dry-run

# 4. 轻量检查执行计划（不初始化 Qlib、不加载预测或价格）
python quantpits/scripts/order_gen.py --explain-plan

# 5. 输出机器可读的执行计划
python quantpits/scripts/order_gen.py --json-plan

# 6. 查看详细排名 + 多模型判断
python quantpits/scripts/order_gen.py --verbose

# 7. 正式执行但不写 RunManifest（仍写订单和 OperatorLog）
python quantpits/scripts/order_gen.py --no-manifest
```

---

## 执行计划与 Dry Run

订单命令提供两种用途不同的预览方式：

| 模式 | Qlib | 订单计算 | 订单/意见文件 | Manifest | OperatorLog |
|------|:---:|:---:|:---:|:---:|:---:|
| `--explain-plan` | 否 | 否 | 否 | 否 | 否 |
| `--json-plan` | 否 | 否 | 否 | 否 | 否 |
| `--dry-run` | 是 | 是 | 否 | 否 | 否 |
| 默认执行 | 是 | 是 | 按实际非空结果写入 | 是（best-effort） | 是 |
| `--no-manifest` | 是 | 是 | 按实际非空结果写入 | 否 | 是 |

计划模式只读取 workspace 配置，输出稳定 fingerprint，并解释 `--model` / `--combo` 的来源选择。它不会运行 safeguard、初始化 Qlib、访问 recorder/calendar/行情，也不会创建输出目录。相对的 `--output-dir` 和 `--record-file` 始终按当前 workspace 解析，而不是按调用命令时的 cwd 解析。

```bash
source workspaces/Demo_Workspace/run_env.sh

# 人类可读计划
python quantpits/scripts/order_gen.py --explain-plan --run-id order-review

# JSON 计划；stdout 为单一 JSON payload
python quantpits/scripts/order_gen.py --json-plan --run-id order-review

# 真实计算预览，仍会访问 Qlib/预测/行情，但不落盘
python quantpits/scripts/order_gen.py --dry-run --verbose
```

`--run-id` 仅用于运行身份；semantic plan fingerprint 默认不受 run id 变化影响。正式执行默认写入
`output/manifests/order_gen/<run_id>.json`。Manifest 只列出本次实际成功提交的文件；空买单、空卖单或
不存在的意见结果不会被误报为产物。订单/意见文件采用同目录临时文件加原子替换的方式逐文件提交。

计划解析与真实执行共享同一个 prepared prediction source。真实执行按计划中已经解析的 recorder id
加载预测，不会在执行中重新读取映射并选择另一个来源；多模型意见也复用同一次配置快照。

`family_rerank` 的多模型意见采用所用融合 recorder 保存的成员及分组顺序。成员的 recorder 与本次训练记录匹配时才读取预测。缺失或不匹配的来源在意见报告中显示为警告，其他可用来源继续生成意见。

---

## 保存完整候选并按当前现金／开盘观察准备数量

买入建议 CSV 按原始候选顺序保留所有主备，包括锚点价格估算不足一手、`value=0` 的候选。
零估量不取消候选资格，也不把后面的备选提前为主选；`value` 和 `estimated_amount` 仅是日前估量，
交易日须按实际价格、可用资金及费用重新核量。金额范围统计仅包含正估量项，全部为零时不报告范围。
CSV 路径和列名保持；历史建议文件不自动改写。低层正数量订单接口与 paper 记账规则保持原合同。

订单生成可显式加 `--candidate-output output/candidates/week.json`，另外保存完整有序主备、
原持仓及卖出意图、信号来源／摘要、日期、策略和anchor价格。省略此选项时，计划及周期身份不变，旧周期无需补候选文件。

```bash
# 在已激活的工作区生成原建议和可复用候选；dry-run仍零写入
python -m quantpits.scripts.order_gen --candidate-output output/candidates/week.json

# 无需激活环境或初始化Qlib；显式指定研究／账户工作区
python -m quantpits.scripts.prepare_orders --workspace /path/to/workspace \
  --candidates output/candidates/week.json --observation data/open_observation.json --preview

python -m quantpits.scripts.prepare_orders --workspace /path/to/workspace \
  --candidates output/candidates/week.json --observation data/open_observation.json \
  --output-dir output/prepared/week-open
```

观察JSON示例（全部是合成假设，费用须自行明确提供，复用paper execution字段）：

```json
{
  "schema_version": 1,
  "kind": "cash_open_observation",
  "trade_date": "2026-10-27",
  "price_basis": "CASH_OPEN",
  "cash": "1050.00",
  "holdings": [{"instrument": "SH600099", "quantity": 100}],
  "quotes": {
    "SH600001": {"open": "9.60", "previous_close": "10.00", "factor": "1", "previous_factor": "1"}
  },
  "market_rules": {
    "date": "2026-10-27", "source": "synthetic dated rules",
    "boards": {"SH_MAIN": {"normal_limit": true, "limit_rate": "0.10"}}, "instruments": {}
  },
  "execution": {
    "base_fee": "5", "base_rate": "0", "sell_tax_rate": "0.0005",
    "transfer_rates": {"SH": "0.00001", "SZ": "0"}, "lot_size": 100, "cash_reserve": "0"
  }
}
```

执行日须与候选、规则及报价观察一致；价格明确为现金开盘价，H/L不用于猜成交。本工具可事后预演，没有08:45门槛。
现金及持仓均为**当前实际观察**：尚未卖出的持仓仍占名额，不加入原估算卖出款；已更新快照若含净卖出回收，
不会再次加回或扣已发生的卖出费用。现金可如实为负，不足预算时只给出零准备量，不补资金或写回账户。

可买名额受topk、当前持仓数和原target约束，固定每名额预算并留存reserve，复用paper含费精度和100股整手规则。
无开盘价、停牌、触限、规则不明、已持有或买不起一手会逐项记录原因，继续原序递补；全部候选均有结果。
例如旧anchor估量为0的候选，在1050现金、9.60开盘及上述合成费用下可准备100股，占用965.01。
结果仅标记PREPARED／SKIPPED和预计费用，不执行交易或生成账户postimage；实际成交仍通过券商交割及post_trade记录。

输入须在显式workspace内；候选及 `order_preparation.json` 输出在该workspace的output内，符号链接也须满足范围。
不同内容不覆盖，换结果目录即可；相同内容可明确复用。预览不写文件，不重新预测、融合、选择latest或读取账户配置。
项目的新周期可在当期inputs显式设置 `"order_candidates": ["实盘成员ID"]`，由原order步骤一次交出上述候选；见[项目指南](project_cycle.md#新周期可选导出完整订单候选)。未选择时保持旧行为，周期不自动运行数量准备，也不等待开盘价。旧paper计划／账本与分析消费者沿原合同工作。

## 配置要求

脚本运行会通过 `config_loader` 统一合并工作区配置（包含 `prod_config.json`, `model_config.json`, `strategy_config.yaml`）。以下是影响脚本的核心逻辑字段：

运行前可使用只读校验命令提前检查这些配置：

```bash
python -m quantpits.tools.validate_workspace --workspace workspaces/Demo_Workspace --read-only
```

- **market**: (推荐) 交易市场界定（如 `csi300`, `csi1000`）。通常在 `model_config.json` 定义。若缺失，脚本会从预测文件中自动推断，但建议显式指定。
- **benchmark**: (推荐) 交易基准（如 `SH000300`, `SH000852`）。通常在 `model_config.json` 定义。
- **current_cash**: 当前可用现金余额。由 Post-Trade 脚本自动更新维护在 `prod_config.json` 中。
- **current_holding**: 存量持仓状态 `[{"instrument": "...", "amount": "...", "value": "..."}, ...]`。由 Post-Trade 脚本自动更新维护在 `prod_config.json` 中。
- **topk** / **n_drop** / **buy_suggestion_factor**: 订单生成策略参数。定义于 `strategy_config.yaml` 或兼容旧版由根配置管理。
- **sell_out_of_universe**: 是否优先卖出锚点日已不属于 `market` 的持仓。缺省为 `true`，且只接受布尔值；设为 `false` 可停止强制出池卖出，但所有未排名持仓仍计入账户持仓数。

> [!NOTE]
> 启用 `sell_out_of_universe` 时，`market` 和锚点日成分是强制卖出的事实来源。精确成分查询失败会中止订单生成，不会用“预测缺失”推断出池。

---

## 预测数据来源

脚本支持三种预测来源，按优先级：

| 优先级 | 参数 | 来源 | 说明 |
|:---:|------|------|------|
| 1 | `--model` | 单模型 | 从 Qlib 记录加载相关模型的最新预测 |
| 2 | _(默认)_ | Ensemble | 主动加载 `ensemble_records.json` 里的融合记录 |

### 使用单模型（不融合）

```bash
# 只用 gru 模型的预测
python quantpits/scripts/order_gen.py --model gru

# 只用 lightgbm 模型的预测
python quantpits/scripts/order_gen.py --model lightgbm_Alpha158
```



## 处理逻辑

```mermaid
flowchart TD
    A[Stage 0: 初始化 + 加载配置] --> B[Stage 1: 加载预测数据]
    B --> C[Stage 2: 获取价格数据]
    C --> D[Stage 3: 排序 + 持仓分析]
    D --> D2[Stage 3.5: 多模型判断表]
    D2 --> E[Stage 4: 生成卖出订单]
    E --> F[Stage 5: 生成买入订单]
    F --> G[Stage 6: 保存订单文件]
```

### 锚点日期

脚本自动使用 Qlib 日历中**最近的前一交易日**作为锚点日期，与训练脚本逻辑一致。

### 持仓分析逻辑

1. 查询 `market` 在锚点日的精确成分，并将每个账户持仓唯一归为：可排名在池持仓、在池但无可用评分/价格、出池持仓。
2. 出池持仓优先占用 DropN；若出池数量超过 DropN，仍全部提出卖出，普通排名卖出为零。
3. 按 `score` 降序取 TopK + DropN × 买入倍数候选池，并用剩余 DropN 名额选择普通排名卖出。
4. 缺少有效卖价的出池持仓标记为待处理，不生成数值订单，也不产生买入容量；在池但无评分/价格的持仓继续计数。
5. `target_buy_count = max(topk - (账户持仓数 - 可生成卖单数), 0)`；买入候选排除全部当前持仓，避免同周期卖出后又买回。

数量继续按现有算法使用当前现金、估算卖出金额和已声明现金流重新计算。卖出金额不是成交证据；实际提交买单时只能使用真实可用现金，未成交时应从候选尾部删减。

### 多模型判断表 (Stage 3.5)

**新增功能**：自动加载所有 combo 和单一模型的预测，对关注标的（持仓 + 候选）给出各预测源的 BUY/SELL/HOLD 判断。

判断逻辑（与 Stage 3 持仓分析完全一致）：
- **order_basis**: 使用 Stage 1 加载的同一份预测（经 price merge），与实际订单 **100% 一致**
- **combo_*/model_***: 各预测源独立模拟换仓决策

判断符号：
- **HOLD**: 持仓在候选池内，或池外但非最差 DropN
- **SELL**: 持仓在候选池外，且为最差 DropN
- **BUY**: 非持仓，排名靠前的买入候选（数量 = 卖出数）
- **BUY***: 非持仓，备选买入（应对停牌等）
- **--**: 非持仓，不在买入候选范围

输出包含：
- `model_opinions_{date}.csv` — 每行一个标的，每列一个预测源的判断
- `model_opinions_{date}.json` — combo 组成信息 + 模型参与关系 + 判断图例

使用 `--verbose` 在终端查看判断表：
```bash
python quantpits/scripts/order_gen.py --verbose --dry-run
```

#### 可视化模型排名

可使用 `plot_model_opinions.py` 快速绘制出各标的在各个模型中的排名折线图：
```bash
python quantpits/tools/plot_model_opinions.py
# 默认自动查找最新生成的 csv，或指定文件：--input output/model_opinions_2026-02-24.csv
```

### 资金计算

```
可用现金 = 当前余额 + 预估卖出回收 + 当日出入金
每标的预算 = 可用现金 / 需要买入标的数
买入估量（股） = max(0, floor(每标的预算 / 涨停估价 / 100) × 100)
```

---

## 输出文件

```
output/
├── sell_suggestion_{source}_{date}.csv       # 卖出订单
├── buy_suggestion_{source}_{date}.csv        # 有序买入备选（含零估量）
├── model_opinions_{date}.csv                 # 多模型判断表
├── model_opinions_{date}.json                # 模型组成信息
└── manifests/order_gen/{run_id}.json         # 本次实际产物与安全摘要
```

其中 `{source}` 为 `ensemble`、模型名（如 `gru`）或 `custom`。

### 订单字段

| 字段 | 说明 |
|------|------|
| `instrument` | 标的代码 |
| `datetime` | 交易日期 |
| `value` | 数量（股）；买入为日前估量，0 仍保留候选资格 |
| `estimated_amount` | 预估金额 |
| `score` | 预测分数 |
| `current_close` | 当前复权收盘价 |

### 多模型判断表字段

| 字段 | 说明 |
|------|------|
| `instrument` | 标的代码（index） |
| `order_basis` | 与实际订单一致的 BUY/SELL/HOLD 判断 |
| `combo_{name}` | 每个 combo 的 BUY/SELL/HOLD 判断 |
| `model_{name}` | 每个单一模型的 BUY/SELL/HOLD 判断 |

---

## 完整参数一览

```
python quantpits/scripts/order_gen.py --help

可选参数:
  --model TEXT             使用单模型预测（从 Qlib 记录加载）
  --output-dir TEXT        输出目录 (默认 output)
  --record-file TEXT       训练记录文件，用于加载单模型预测
  --dry-run                执行完整订单计算，但不写入文件
  --verbose                显示详细的排名和价格信息
  --combo TEXT             指定融合组合名称
  --explain-plan           仅打印轻量执行计划，不初始化 Qlib、不写文件
  --json-plan              输出机器可读 JSON 计划；隐含 explain-plan
  --run-id TEXT            显式指定计划运行 ID
  --no-manifest            正式执行但不写 RunManifest（OperatorLog 仍写入）
```

---

## 典型工作流

### 场景 1：完整例行流程

```bash
# Step 1: 训练 / 预测
python quantpits/scripts/static_train.py --full

# Step 2: 组合搜索组合
python quantpits/scripts/brute_force_fast.py --max-combo-size 3

# Step 3: 融合回测（所有 combo）
python quantpits/scripts/ensemble_fusion.py --from-config-all

# Step 4: 处理上周交易（如有）
python quantpits/scripts/prod_post_trade.py

# Step 5: 生成订单
python quantpits/scripts/order_gen.py

# Step 6: 生成信号排名（分享用）
python quantpits/scripts/signal_ranking.py --all-combos
```

### 场景 2：只用单模型

```bash
# 用 gru 模型预测直接生成订单
python quantpits/scripts/order_gen.py --model gru
```

### 场景 3：先预览再生成

```bash
# 预览订单 + 查看多模型判断
python quantpits/scripts/order_gen.py --dry-run --verbose

# 确认无误后正式生成
python quantpits/scripts/order_gen.py
```

---

### 阶段 2: 价格数据获取

脚本现在会扫描预测数据中的所有标的，并**自动**获取它们的最新复权全价、涨停价和跌停价。这种方式显著提高了系统的健壮性，即使在 `market` 配置不完全匹配的情况下，也能确保获取到正确的价格用于计算下单量。

> [!IMPORTANT]
> 本脚本需要以下前置条件：
> 1. `output/predictions/` 中存在预测文件（来自训练/融合脚本）
> 2. `config/prod_config.json` 中的持仓和现金已更新（来自 post-trade 脚本）
> 3. `config/strategy_config.yaml` 已定义 TopK 和 DropN 等策略参数。

> [!TIP]
> 建议在正式运行前先用 `--dry-run --verbose` 确认订单计划。

---

## 与其他脚本的关系

| 脚本 | 用途 | 输入 | 输出 |
|------|------|------|------|
| `static_train.py --full` | 训练模型 | configs | `latest_train_records.json` |
| `brute_force_fast.py` | 组合搜索 | train records | leaderboard |
| `ensemble_fusion.py` | 融合回测 | 选定模型 | 融合预测 + 绩效 |
| `prod_post_trade.py` | 处理交易 | 交易文件 | 更新持仓/现金 |
| `signal_ranking.py` | 信号排名 | 融合预测 | Top N 排名 CSV |
| **`order_gen.py`** | **生成订单** | **预测 + 持仓** | **买卖建议 + 多模型判断** |

# Order Generation Guide

## Overview

`scripts/order_gen.py` is used to generate target buy/sell order suggestions based on ensemble fusion or single-model predictions.

**This script is the final step of the operational workflow.** It must be run after predictive data is available and actual post-trade conditions have been reconciled.

**Workflow Pipeline Placement**: Training → Ensemble Search → Fusion Backtest → Post-Trade → **Order Generation (This Step)**

| Script | Purpose |
|------|------|
| `order_gen.py` | Generates buy/sell suggestion CSV files natively dependent upon predictions + current holdings |

---

## Quick Start

```bash
cd QuantPits

# 1. Use default ensemble fused prediction (Most common operation)
python quantpits/scripts/order_gen.py

# 2. Use specific single-model prediction (Bypass fusion)
python quantpits/scripts/order_gen.py --model gru

# 3. Dry-run inspection (Exhibits mapping without writing serialization to disk)
python quantpits/scripts/order_gen.py --dry-run

# 4. Inspect a lightweight plan without initializing Qlib
python quantpits/scripts/order_gen.py --explain-plan

# 5. Emit the plan as machine-readable JSON
python quantpits/scripts/order_gen.py --json-plan

# 6. Verbose outputs examining detailed ranks + multi-model opinions
python quantpits/scripts/order_gen.py --verbose

# 7. Execute without a RunManifest (orders and OperatorLog are still written)
python quantpits/scripts/order_gen.py --no-manifest
```

---

## Execution Plans and Dry Runs

Order generation provides two different preview mechanisms:

| Mode | Qlib | Calculation | Order/opinion files | Manifest | OperatorLog |
|------|:---:|:---:|:---:|:---:|:---:|
| `--explain-plan` | No | No | No | No | No |
| `--json-plan` | No | No | No | No | No |
| `--dry-run` | Yes | Yes | No | No | No |
| Default execution | Yes | Yes | Actual non-empty results only | Best effort | Yes |
| `--no-manifest` | Yes | Yes | Actual non-empty results only | No | Yes |

Plan modes read workspace configuration only, produce a stable fingerprint, and explain `--model` / `--combo` source selection. They do not run the safeguard, initialize Qlib, access recorders/calendars/market data, or create output directories. Relative `--output-dir` and `--record-file` values are resolved under the active workspace rather than the caller's current working directory.

```bash
source workspaces/Demo_Workspace/run_env.sh

# Human-readable plan
python quantpits/scripts/order_gen.py --explain-plan --run-id order-review

# JSON plan; stdout is one JSON payload
python quantpits/scripts/order_gen.py --json-plan --run-id order-review

# Full calculation preview: reads Qlib data but writes nothing
python quantpits/scripts/order_gen.py --dry-run --verbose
```

`--run-id` identifies a run; the semantic plan fingerprint excludes run-id changes by default. Real execution writes
`output/manifests/order_gen/<run_id>.json` by default. A manifest lists only files committed by that run: empty buy/sell
results and missing opinion results are not reported as artifacts. Each order/opinion file is committed atomically with a
sibling temporary file and replacement.

Planning and execution share one prepared prediction source. Execution loads the recorder id resolved during planning
instead of reopening mappings to select a source again, and model opinions reuse the same configuration snapshot.

For `family_rerank`, the order report takes membership and group order from the saved record for the fused signal. It loads a member's predictions when the saved recorder matches the supplied training records. Missing or conflicting sources appear as warnings, and available members still produce opinions.

---

## Save complete candidates and prepare quantities from current cash and cash-open observations

Buy suggestion CSVs retain every primary and backup candidate in its original order, including candidates with an anchor-price estimate of less than one lot (`value=0`). A zero estimate does not revoke eligibility or promote later backups. `value` and `estimated_amount` are advance estimates; recalculate quantities using actual prices, available cash and fees on the trading day. The estimated cost range includes only positive estimates; no range is reported when all estimates are zero. CSV paths and columns are unchanged. Historical suggestions are not rewritten automatically. The low-level positive-quantity order interface and paper accounting retain their existing contracts.

Add `--candidate-output output/candidates/week.json` to also save the complete ordered primary/backup list, original holdings and sell intentions, signal identity/digest, dates, strategy and anchor prices. Without the option, plan and cycle identities remain unchanged; old cycles need no candidate file.

```bash
# Generate the original suggestions and reusable candidates in an activated workspace.
python -m quantpits.scripts.order_gen --candidate-output output/candidates/week.json

# This entry needs no environment activation, Qlib or MLflow initialization.
python -m quantpits.scripts.prepare_orders --workspace /path/to/workspace \
  --candidates output/candidates/week.json --observation data/open_observation.json --preview

python -m quantpits.scripts.prepare_orders --workspace /path/to/workspace \
  --candidates output/candidates/week.json --observation data/open_observation.json \
  --output-dir output/prepared/week-open
```

Example observation (synthetic assumptions; supply your own explicit fees using the existing paper execution fields):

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

Candidate, rule and quote dates must match execution. Prices explicitly mean cash opening observations; H/L never imply execution. Retrospective preparation is allowed without an 08:45 gate.
Cash and holdings are current observations. Uncompleted sells release no cash or slots. If an updated snapshot already includes actual net sell proceeds, the tool neither adds them again nor charges historical sell fees again. Negative cash remains truthful and produces zero affordable quantities without funding or account writes.

Slots are bounded by topk, current holding count and the original target. Fixed per-slot budgets, reserve cash, Decimal fee rounding and ordinary 100-share lots follow paper semantics. Missing open, suspension, price limits, unknown rules, already-held securities and insufficient budgets receive individual reasons while later original candidates remain eligible. Every candidate gets a result. A zero-estimate candidate can prepare 100 shares at 9.60 from 1050 cash under the example fees, consuming 965.01.
Results use PREPARED/SKIPPED and estimated fees. They execute no trades and create no account postimage; broker evidence and post_trade still record actual trading.

Inputs must stay inside the explicit workspace; candidate and `order_preparation.json` outputs must resolve inside its output directory, including through symlinks. Different content is never overwritten; choose a new result directory. Identical content can be explicitly reused. Preview writes nothing and never reruns prediction/fusion, selects latest or reads account configuration. A new project cycle can explicitly select `"order_candidates": ["actual-member-id"]` in its inputs so the original order step exports these candidates once; see the [project guide](project_cycle.md#optional-complete-order-candidates-for-a-new-cycle). Requests without selection retain their behavior. Cycles never run quantity preparation automatically or wait for opening prices. Existing paper plans/journals and analysis consumers retain their contracts.

## Configuration Requirements

The script loads unified workspace parameters implicitly leveraging `config_loader` (which aggregates `prod_config.json`, `model_config.json`, and `strategy_config.yaml`). Below are the vital operative boundaries steering execution logic:

Before running it, use the read-only validator to catch config issues early:

```bash
python -m quantpits.tools.validate_workspace --workspace workspaces/Demo_Workspace --read-only
```

- **market**: (Recommended) Target operational universe (e.g., `csi300`, `csi1000`). Customarily bounded centrally inside `model_config.json`. If omitted, the architecture auto-infers data scopes utilizing target prediction limits.
- **benchmark**: (Recommended) Index metric boundaries (e.g., `SH000300`, `SH000852`). Built into `model_config.json`.
- **current_cash**: Current liquid balance limits defining order sizes. Systematically maintained via Post-Trade executing upon `prod_config.json`.
- **current_holding**: Active held component quantities arrays. Systematically maintained via Post-Trade executing upon `prod_config.json`.
- **topk** / **n_drop** / **buy_suggestion_factor**: Order-generation strategy parameters in `strategy_config.yaml`.
- **sell_out_of_universe**: Prioritizes holdings that are not members of `market` on the exact anchor date. It defaults to `true` and accepts booleans only. Setting it to `false` disables forced exits, while every unranked holding still counts toward the account total.

> [!NOTE]
> When `sell_out_of_universe` is enabled, exact anchor-date membership is authoritative. A membership query failure stops order generation; missing predictions are never treated as proof of a universe exit.

---

## Predictive Data Sources

The processing pipeline prioritizes prediction sources via a hierarchical tier:

| Priority | Parameter | Source | Description |
|:---:|------|------|------|
| 1 | `--model` | Single Model | Auto-loads target native Qlib prediction record |
| 2 | *(Default)* | Ensemble | Loads active `ensemble_records.json` default combo bounds |

### Scenario 1: Nominal Routine Process

```bash
# Operate exclusively utilizing the gru prediction trace
python quantpits/scripts/order_gen.py --model gru

# Operate exclusively utilizing the lightgbm architecture
python quantpits/scripts/order_gen.py --model lightgbm_Alpha158
```



## Execution Logic

```mermaid
flowchart TD
    A[Stage 0: Init + Load config] --> B[Stage 1: Ingest predictions]
    B --> C[Stage 2: Fetch pricing parameters]
    C --> D[Stage 3: Ranking + Position reconciliation]
    D --> D2[Stage 3.5: Multi-model opinion matrix]
    D2 --> E[Stage 4: Generate SELL vectors]
    E --> F[Stage 5: Generate BUY vectors]
    F --> G[Stage 6: Serialize targets to IO bounds]
```

### Anchor Dates

The architecture automatically infers the **most recent previous trading day** according to the Qlib calendar interface, remaining chronologically synchronized with the explicit training parameters.

### Position Reconciliation Formula

1. Observe exact `market` membership at the anchor date and classify every account holding once as ranked eligible, eligible but unscored/unpriced, or out of universe.
2. Universe exits consume the DropN budget first. If exits exceed DropN, all exits remain intended and no normal rank sell is selected.
3. Build the existing `TopK + DropN × Buy Suggestion Factor` buffer and use any remaining DropN slots for the lowest-ranked eligible holdings outside it.
4. A universe exit without a usable sell price remains pending and creates no buy capacity. Eligible unscored/unpriced holdings remain counted.
5. `target_buy_count = max(topk - (account holdings - generatable sells), 0)`. Buy candidates exclude every current holding to prevent same-cycle sell/buy reversals.

Sizing still uses current cash, estimated sell proceeds, and declared cash flow. Estimated proceeds are not fill evidence; operators must submit buys only against actual available cash and trim candidates from the tail when sells do not fill.

### Multi-Model Opinion Matrix (Stage 3.5)

**Feature**: Auto-loads prediction matrices encompassing all active combos alongside single models, aggregating them to deliver comprehensive BUY/SELL/HOLD judgment assessments targeting focus assets (Held + Candidate pools).

Decision Protocols (Matched identically to Stage 3 positioning):
- **order_basis**: Inherently operates using tracking parameters strictly derived from Stage 1 limits (price-merged); guarantees **100% equivalence** to actual triggered permutations.
- **combo_*/model_***: Simulates identically scoped swapping logic mapping individually.

Signal Flags:
- **HOLD**: Equities persisting inside bounds, or those outside boundaries bypassing the worst bounds `DropN`.
- **SELL**: Equities located strictly outside bounds encompassing exclusively the absolute worst positional `DropN`.
- **BUY**: Unheld targets riding topmost rankings bounded symmetrically targeting active Sell quantities.
- **BUY***: Unheld targets assigned strictly as alternates (Substitutes protecting against execution faults e.g. trade suspensions).
- **--**: Unheld components neglected entirely by Top parameters scaling.

Export Targets:
- `model_opinions_{date}.csv` — Matrix grid mapping asset rows dynamically across diverse algorithm opinion structures.
- `model_opinions_{date}.json` — Lexicon rendering combo matrices schemas + index component logic sets + legend mapping blocks.

Activate terminal monitoring mapping appending `--verbose`:
```bash
python quantpits/scripts/order_gen.py --verbose --dry-run
```

#### Visualizing Model Placements

Utilize `plot_model_opinions.py` yielding accelerated ranked line chart extrapolations targeting discrete assets arrayed sequentially across the algorithm framework mapping:
```bash
python quantpits/tools/plot_model_opinions.py
# Natively auto-locates newest mapped artifacts, or explicit targeting: --input output/model_opinions_2026-02-24.csv
```

### Capital Mechanics

```text
Available Capital = Existing Balance + Estimated Sell Reclamation Proceeds + Inter-day Deposits
Lot Budget = Available Capital / Gross Buys Triggered
Estimated Buy Shares = max(0, floor(Lot Budget / Limit-Up Expected Bounds / 100) × 100)
```

---

## Artifact Outcomes

```text
output/
├── sell_suggestion_{source}_{date}.csv       # Sell permutation targets
├── buy_suggestion_{source}_{date}.csv        # Ordered buy candidates, including zero estimates
├── model_opinions_{date}.csv                 # Aggregated prediction multi-matrix
├── model_opinions_{date}.json                # Matrix component schemas
└── manifests/order_gen/{run_id}.json         # Actual artifacts and safe run summary
```

(`{source}` scales dynamically mapping toward `ensemble`, active algorithm parameters `gru`, or explicit `custom` flags.)

### Order Trajectories

| Field | Meaning |
|------|------|
| `instrument` | Asset code identifier |
| `datetime` | Target operational mapping date |
| `value` | Shares; buys are advance estimates, and zero retains candidate eligibility |
| `estimated_amount` | Capital proxy boundary approximations |
| `score` | Native prediction index evaluation |
| `current_close` | Adjusted prevailing closing evaluation price vector |

### Multi-Model Map Columns

| Identity | Schema Reference |
|------|------|
| `instrument` | Matrix indexing asset vectors |
| `order_basis` | Unbiased decision mapping tracking generated action targets perfectly |
| `combo_{name}` | Standalone combo prediction logic trace mappings |
| `model_{name}` | Standalone explicit prediction components tracing bounds |

---

## Complete Parameter Reference

```text
python quantpits/scripts/order_gen.py --help

Optional Overrides:
  --model TEXT             Utilize explicitly defined algorithm (Loaded from Qlib records)
  --output-dir TEXT        Output targets (Default output)
  --record-file TEXT       Train-record mapping used for single-model predictions
  --dry-run                Run the full calculation without writing files
  --verbose                Activate heavy debug/trace components exhibiting rank lists
  --combo TEXT             Select an ensemble combo
  --explain-plan           Print a lightweight plan without Qlib initialization or writes
  --json-plan              Emit a machine-readable JSON plan; implies explain-plan
  --run-id TEXT            Set an explicit plan run ID
  --no-manifest            Execute without a RunManifest; OperatorLog is still written
```

---

### Stage 2: Fetch Pricing Parameters

The script now scans all instruments identified within the prediction data and **automatically** retrieves their latest adjusted full price, limit-up price, and limit-down price. This significantly enhances system robustness, ensuring that correct pricing data is secured for lot size calculation even if the `market` configuration is not perfectly aligned.

## Core Dependencies

> [!IMPORTANT]
> The engine mandates adherence strictly following:
> 1. Accessible Qlib record IDs tracing upstream generator algorithms (Fusion/Prediction mappings).
> 2. Synchronized array variables referencing native parameters scaling inside `config/prod_config.json` denoting absolute capital + asset boundaries explicitly synced (Managed via `post-trade`).
> 3. `config/strategy_config.yaml` stores native topk/n_drop strategy limit bounds explicitly mapping to execution definitions.

> [!TIP]
> Executing `--dry-run --verbose` is heavily advocated preventing critical misallocations prior to actual execution orders mapping.

# 03 Ensemble Fusion Guide

## Overview

`scripts/ensemble_fusion.py` is used to conduct fusion prediction, backtesting, and risk analysis on **user-selected model combinations**.

**Multi-Combo Mode Supported**: Define multiple combos in `config/ensemble_config.json`, mark one as `default`, and run all combinations to compare performance simultaneously.

**Workflow Pipeline Placement**: Training → Ensemble Search → Combo Selection → **Fusion Backtesting (This Step)** → Order Generation / Signal Ranking

Fusion computes ensemble scores from saved member predictions; it does not call member models again.
Existing accompanying research analysis remains available. The standalone fusion leaderboard crops
historical PortAna reports and is a historical reference: it does not establish common initial cash,
positions or costs. For a project's models versus its actual saved ensemble, use
[`run_cycle evaluate`](project_cycle.md#compare-saved-model-and-ensemble-signals), which creates fresh
accounts under common group conditions and reads the original full-history ensemble output.
It does not re-fuse scores or modify original ICIR weighting dependencies. Old reports remain intact.

## Quick Start

```bash
cd QuantPits

# 1. Equal-weight fusion (directly specify models)
python quantpits/scripts/ensemble_fusion.py \
  --models gru,linear_Alpha158,alstm_Alpha158

# 2. Read the default combo from ensemble_config.json
python quantpits/scripts/ensemble_fusion.py --from-config

# 3. Run a specific named combo
python quantpits/scripts/ensemble_fusion.py --combo combo_A

# 4. Run all combos and generate comparisons
python quantpits/scripts/ensemble_fusion.py --from-config-all

# 5. Explain the execution plan only; do not initialize Qlib or write files
python quantpits/scripts/ensemble_fusion.py --from-config-all --explain-plan
```

## Complete Parameter List

| Parameter | Default | Description |
|------|-------|------|
| `--models` | None | Comma-separated model name list (Directly specified, highest priority) |
| `--from-config` | false | Reads the `default` combo from `config/ensemble_config.json` |
| `--from-config-all` | false | Runs all enabled combos and generates cross-combo comparisons |
| `--include-disabled-combos` | false | Explicitly permits disabled combos for research; does not mutate config |
| `--combo` | None | Runs a specifically named combo |
| `--method` | `equal` | Weighting mode: `equal` / `icir_weighted` / `manual` / `dynamic` |
| `--weights` | None | Manual weights string, e.g., `"gru:0.6,linear_Alpha158:0.4"` |
| `--freq` | `None` | Backtest frequency: `day` / `week` (Default: read from the workspace merged config / `model_config.json`) |
| `--training-mode` | `None` | Filter models by mode (e.g. `static` or `rolling`); defaults to automatic resolution |
| `--record-file` | `latest_train_records.json` | Train records pointer |
| `--output-dir` | `output/ensemble` | Output directory; relative paths are resolved under the active workspace root |
| `--no-backtest` | false | Skip backtesting execution |
| `--no-charts` | false | Skip chart generation |
| `--start-date` | None | Filter start date YYYY-MM-DD |
| `--end-date` | None | Filter end date YYYY-MM-DD |
| `--only-last-years N` | `0` | Use only the last N years of data (Designed exclusively for OOS testing) |
| `--only-last-months N` | `0` | Use only the last N months of data (Designed exclusively for OOS testing) |
| `--detailed-analysis` | false | Generates a detailed backtest analysis report (similar to production reports) |
| `--verbose-backtest` | false | Enables verbose mode for Qlib backtesting |
| `--norm-method` | `rank` | Cross-sectional normalization: `rank` (percentile [0,1], recommended) or `zscore` |
| `--explain-plan` | false | Print a dry-run execution plan and exit without Qlib initialization or writes |
| `--json-plan` | false | Emit a machine-readable JSON plan; implies dry-run |
| `--run-id` | auto-generated | Set the run ID used by the plan and manifest |
| `--no-manifest` | false | Disable writing `output/manifests/ensemble_fusion/<run_id>.json` during actual execution |

## Dry-run and Run Manifests

Before a real run, inspect the execution plan:

```bash
python quantpits/scripts/ensemble_fusion.py --from-config-all --explain-plan
```

This command only reads workspace configs and train records. It prints the resolved combos, input fingerprints, planned writes, and expensive steps. Planned writes include report CSV/JSON files, the manifest, and NAV/dynamic-weight PNG placeholders when `--no-backtest` / `--no-charts` are not set. It does not trigger the safeguard, initialize Qlib, load recorders, or write to `output/`, `data/`, or `config/`.

Schedulers or CI jobs can use the JSON form:

```bash
python quantpits/scripts/ensemble_fusion.py --from-config-all --json-plan
```

Actual execution writes a run manifest by default:

```text
output/manifests/ensemble_fusion/<run_id>.json
```

The manifest records the `run_id`, plan fingerprint, input config fingerprints, resolved combos, execution status, and result summary. `data/operator_log.jsonl` links the same run with `run_id`, `manifest_path`, and `plan_fingerprint`. Use `--no-manifest` when you need the old no-manifest side-effect profile.

Implementation note: `ensemble_fusion.py` is now a thin CLI/process adapter. The argument contract and prepare/explain/execute routing live in the typed command runner in `quantpits/ensemble/command.py`. Plan rendering, manifest handling, OperatorLog linkage, and the execution lifecycle live in `quantpits/ensemble/service.py`; run-level execution context, prediction-loading boundaries, and expected execution errors live in `quantpits/ensemble/execution.py`. The engine layer does not call `sys.exit()`: the CLI adapter maps usage/plan errors to exit code 2 and maps no-executable-model or empty-filtered-prediction failures to exit code 1. Importing the script no longer changes the process `cwd`; during real execution, the service resolves relative paths such as `--output-dir` and `--prediction-dir` under the active workspace root. Single-combo Stage 2-10 orchestration lives in `quantpits/ensemble/pipeline.py`; prediction persistence, fusion ledger writes, deterministic analytics, Qlib backtest execution, risk/leaderboard reporting, and chart generation live in `quantpits/ensemble/persistence.py`, `quantpits/ensemble/ledger.py`, `quantpits/ensemble/analytics.py`, `quantpits/ensemble/backtest.py`, `quantpits/ensemble/risk_report.py`, and `quantpits/ensemble/charts.py`. The script keeps thin same-name wrappers for existing patch/import compatibility.

For programmatic use, prefer `quantpits.ensemble.command.run_ensemble_command()` with explicit `EnsembleCommandRequest` and `EnsembleCommandDependencies` values. It returns a structured outcome or raises a typed domain error without terminating the host process, making it suitable for tests, notebooks, schedulers, and future pipeline integrations.

## Multi-Combo Configurations

### Configuration Format (`config/ensemble_config.json`)

```json
{
  "combos": {
    "combo_A": {
      "models": ["gru", "linear_Alpha158", "TabNet_Alpha158", "mlp"],
      "method": "equal",
      "default": true,
      "description": "Original four-model equal weight ensemble"
    },
    "combo_B": {
      "models": ["gru", "linear_Alpha158", "alstm_Alpha158"],
      "method": "icir_weighted",
      "default": false,
      "description": "Three-model ICIR weighted"
    }
  },
  "min_model_ic": 0.00
}
```

**Key Notes**:
- `combos` dictionary, where each key represents a combo name.
- Each combo requires `models` and `method` fields.
- **Exactly one** combo must be flagged as `"default": true`.
- Script remains backward compatible with older flat formats (single `models` array + `ensemble_method`).

## Configuring Ensembles from Search Results

Once you have identified recommended model combinations through brute force searching (see [02_BRUTE_FORCE_GUIDE](02_BRUTE_FORCE_GUIDE.md)), follow these steps to use them in the production pipeline:

### Step 1: Review search reports
Open the summary report in your run directory: `output/ensemble_runs/{your_run}/summary.md`. Look for combinations that perform well across both In-Sample (IS) and Out-Of-Sample (OOS) metrics.

### Step 2: Update `ensemble_config.json`
Select 2-3 robust combinations and add them to the `combos` section of `config/ensemble_config.json`. 

Example of mapping from `summary.md` to `ensemble_config.json`:
If `summary.md` shows a top combo with models `gru_Alpha158, transformer_Alpha360`, your config should look like:
```json
"combos": {
  "stable_growth": {
    "models": ["gru_Alpha158", "transformer_Alpha360"],
    "method": "equal",
    "default": true
  }
}
```

### Step 3: Verify and Set Default
Run the fusion script to compare all configured combos:
```bash
python quantpits/scripts/ensemble_fusion.py --from-config-all
```
Review the comparisons in `output/ensemble/combo_comparison_{date}.csv` and mark your preferred combo as `"default": true` for subsequent order generation.

> [!TIP]
> Selected combinations are intended to be persistent. You only need to re-run the search phase if you add or remove models, or if the market regime shifts significantly after retraining.


## Execution Modes

### Single Combo Mode

```bash
# Directly specify models (Bypasses config files)
python quantpits/scripts/ensemble_fusion.py --models gru,linear_Alpha158 --method equal

# Read default combo from configuration
python quantpits/scripts/ensemble_fusion.py --from-config

# Run specific combo
python quantpits/scripts/ensemble_fusion.py --combo combo_B
```

### Multi Combo Mode

```bash
# Run all combos + generate inter-combo disparity comparison
python quantpits/scripts/ensemble_fusion.py --from-config-all
```

### OOS (Out-Of-Sample) Verification Testing

If you utilized parameters like `--exclude-last-years 1` during the combo-seeking phase (via `brute_force_fast.py`) to fence off this year's data as OOS, you can leverage the following command to exclusively test pure forward OOS extrapolation performance just before taking the combo live.

> [!IMPORTANT]
> **Comparison of OOS Validation Scenarios**
> | Phase | Tool | Purpose | Source |
> |------|------|------|------|
> | **Search Phase** | `brute_force --exclude-last-years` + `analyze_ensembles.py` | Prevent IS overfitting among **thousands of candidates**. | [02_GUIDE](02_BRUTE_FORCE_GUIDE.md) |
> | **Pre-deployment** | `ensemble_fusion.py --only-last-years` | Final verification of **selected candidates** on OOS data. | This Section |

You can execute performance tests exclusively bounding the recent 1 year OOS trajectory:


```bash
# ========================================
# Execute performance tests exclusively bounding the recent 1 year OOS trajectory
# ========================================
python quantpits/scripts/ensemble_fusion.py --from-config --only-last-years 1
```

In this mode, generated net value metrics and attribution parameters will be **strictly bounded to only the final 1 year period**.

This mode will:
1. Load all combo-related prediction data synchronously once (shared pooling to prevent duplicated extraction costs).
2. Execute Stages 2-8 per combo sequentially (Correlation → Weighting → Fusion → Serialization → Backtest → Risk Analytics → Charting).
3. Produce tabular and visual cross-reference comparisons.

## Weighting Modes

### `equal` — Equal Weighting (Default)
Each model receives identical weighting. Simple and robust; serves as the baseline matrix.

### `icir_weighted` — ICIR Weighted
Distributes allocation coefficients strictly scaled to model ICIR metrics (Higher ICIR = Greater Weight).

### `manual` — Manual Interjection
Specified via `--weights` parameter string or via the `manual_weights` field inside combo configurations.

```bash
python quantpits/scripts/ensemble_fusion.py \
  --models gru,linear_Alpha158 \
  --method manual \
  --weights "gru:0.6,linear_Alpha158:0.4"
```

### `dynamic` — Dynamic Allocation
Leverages rolling 60-day window assessments targeting TopK position Sharpe Ratios to dynamically recalibrate distribution weights forward.

### `family_rerank` — Two-stage cross-sectional family ranking

Declare the groups under `combos` in `config/ensemble_config.json`. This example defines a single default combo.

```json
{
  "combos": {
    "FamilyRank": {
      "method": "family_rerank",
      "default": true,
      "groups": {
        "sequence": ["gru_Alpha360@static", "lstm_Alpha360@static"],
        "trees": ["lightgbm_Alpha158@static"]
      }
    }
  }
}
```

- Declare at least two nonempty groups. Each resolved model key can appear once. The engine derives `models` in group order. An explicit `models` list must resolve to the same members. The order report reads the groups and member recorders from the saved fusion record.
- Groups are equally weighted by default. Explicit `group_weights` must cover every group, use finite nonnegative numbers, and have a positive total. The engine normalizes them. This method requires `--norm-method rank`.
- For each trading session, compute percentile ranks among each model's available scores, average the available members in each group, and rank the group means. Ties use average ranks and a singleton ranks at `1.0`. After the second ranking, a missing group contributes `0.5`. An instrument needs a score from a positive-weight group to enter the output. Saving requires valid scores on the anchor session.
- Every member of a selected family combo needs at least one finite score on the anchor session. Individual instruments may have missing scores. The strict loader reports `missing_anchor_scores` for a member with no finite anchor scores and stops the run before executing any selected combo. The failure manifest records all requested members and their validation statuses.
- The execution plan, manifest, configuration snapshots, and backtest ledger record the groups, their order, and normalized weights. `family_rerank_loo_corr` measures score correlation after removing one member and recomputing the fusion. The snapshot gives reasons for undefined results in `unavailable`.
- A `run_cycle` project explicitly selects static models and the combo name. The cycle records a fingerprint of the family configuration and checks it when resuming an unfinished fusion. Completed steps use their saved signal evidence.

Select the combo with `--combo FamilyRank`. `--from-config-all` processes every enabled combo. The pure Python function is `quantpits.ensemble.transforms.family_rerank`. It takes raw predictions with a `datetime` and `instrument` index and one column per model.

## Process Flow

```text
Stage 0: Initialize Qlib + Parse Configuration
Stage 1: Load the selected predictions, share normalized scores across linear combos, and retain raw scores for family reranking
--- Iterated per combo ---
Stage 2: Correlation Analysis (Confined to combo models)
Stage 3: Compute Weights
Stage 4: Signal Fusion
Stage 5: Serialize Prediction Result Streams
Stage 6: Exhaustive Backtest (Muteable)
Stage 7: Risk Diagnostics + Leaderboards
Stage 8: Visual Rendering (Muteable)
--- Multi-Combo Addendum ---
Cross-combo Comparison Table + Merged Net Value Crossover Plot
```

## Output Artifacts

Actual execution also updates workspace state files: `config/ensemble_records.json` stores combo → recorder_id mappings and the default pointer, while completed backtests append one record to `data/fusion_run_ledger.jsonl` for downstream deep analysis. Dry-runs (`--explain-plan` / `--json-plan`) do not write these files.

### Input integrity and MLflow lineage

Production fusion is fail-closed. Every declared model must resolve to one exact recorder, `pred.pkl` must exist, and its actual prediction end date must equal the training record `anchor_date`. Declared, resolved, loaded, and prediction-frame members must match exactly; a combo is never silently executed with the subset that happened to load. Use `--models` to honestly name an intentional research subset.

For Training Record V2, fusion resolves each member from `model_records[model@mode]` and carries
its experiment, recorder, operation, source lineage, and declared prediction end into evidence. It
still verifies the actual MLflow recorder and persisted `pred.pkl`; top-level compatibility fields
never override explicit V2 identity.

`enabled` defaults to `true`. `--from-config-all` skips `enabled: false` combos. Running a disabled combo requires the explicit `--include-disabled-combos` research opt-in. The production default must be the single enabled default.

Real execution separately checks the MLflow tracking backend, writable experiment artifact location, every source recorder artifact URI, and the new output recorder. Local resources must be contained by the canonical active workspace path. Duplicate writable experiment names stop execution before output creation. `--explain-plan` remains lightweight: it shows static declarations and marks MLflow containment and freshness as deferred execution checks.

Read-only audit example:

```bash
python -m quantpits.tools.audit_mlflow_workspace \
  --workspace workspaces/Demo_Workspace \
  --experiment Ensemble_Fusion \
  --write-experiment Ensemble_Fusion \
  --json
```

Audit output exposes only the workspace name, workspace-relative paths, or `<external>`; it never exposes external absolute paths. The command does not repair, move, or delete MLflow metadata.

If the audit finds duplicate active `Ensemble_Fusion` experiments, do not bypass the gate or let the runtime repair metadata automatically. A human must select the canonical experiment, back up and record before/after experiment IDs and artifact locations, perform a separately reviewed remediation or migration, and rerun the read-only audit. Historical recorders and reviewed orders must not be rewritten.

`ensemble_records.json` keeps the legacy `combos[name] -> recorder_id` contract and adds v2 `combo_meta` lineage: source recorders, per-model anchors, output experiment/artifact, run ID, and plan fingerprint. The pointer is atomically replaced only after output-recorder verification succeeds.

### Single Combo Mode (`--models` or `--from-config`)

```text
output/
├── ensemble/
    ├── ensemble_fusion_config_{date}.json     # Fused configuration state
    ├── correlation_matrix_{date}.csv          # Correlation matrix
    ├── leaderboard_{date}.csv                 # Performance leaderboards
    ├── ensemble_nav_{date}.png                # Net asset value trajectories
    ├── ensemble_weights_{date}.png            # Dynamic weight mapping (dynamic mode)
    └── backtest_analysis_report_{date}.md     # [NEW] Detailed backtest analysis report (--detailed-analysis)
└── manifests/
    └── ensemble_fusion/
        └── <run_id>.json                      # Run manifest
```

### Multi Combo Mode (`--from-config-all` or `--combo`)

```text
output/
├── ensemble/
    ├── ensemble_fusion_config_combo_A_{date}.json
    ├── ensemble_fusion_config_combo_B_{date}.json
    ├── leaderboard_combo_A_{date}.csv       # combo_A performance leaderboard
    ├── leaderboard_combo_B_{date}.csv       # combo_B performance leaderboard
    ├── combo_comparison_{date}.csv           # Tabular cross-reference
    ├── combo_comparison_{date}.png           # Comparative charted trajectories
    └── backtest_analysis_report_{combo}_{date}.md # [NEW] Detailed analysis report for this specific combo
└── manifests/
    └── ensemble_fusion/
        └── <run_id>.json                     # Run manifest
```


> [!NOTE]
> **Understanding Metric Discrepancies: Single Models vs. Ensemble Backtests**
>
> Fusion and brute-force evaluation first apply daily cross-sectional normalization and coverage alignment. The default `--norm-method rank` uses percentile ranks and fills uncovered stocks with neutral `0.5`; explicit `--norm-method zscore` keeps the older Z-Score/intersection semantics. Because normalization, coverage handling, and TopK position bounding differ from raw post-training analysis, single-model backtest results here may reasonably differ slightly from raw metrics viewed through `run_analysis.py`:
> 1. **Isolated Normalization**: Each model is normalized within its own daily prediction universe, so another model's coverage gaps do not skew its score distribution before fusion.
> 2. **Coverage Alignment**: `rank` mode uses the union of model coverages and treats missing coverage as neutral abstention (`0.5`); `zscore` mode keeps NaNs and drops to the current combo intersection at scoring time (`dropna(how='any')`).
> 3. **Benchmarking Alignment**: The sub-model evaluation leaderboard dynamically slices historical records to match the precise temporal boundaries established by the current ensemble matrix index. This constructs a perfect "apples-to-apples" comparison avoiding overlapping timeframe distortion.

## Typical Operations Sequence

```bash
# Step 1: Train targeted algorithms
python quantpits/scripts/static_train.py --full

# Step 2: Exhaust combos targeting highest robustness
python quantpits/scripts/brute_force_fast.py --exclude-last-years 1

# Step 3: Parse results, push selected structures into the configuration
cat output/ensemble_runs/brute_force_fast_*/summary.md
# Adjust config/ensemble_config.json appending multiple combosly

# Step 4: Fire multi-combo validation
python quantpits/scripts/ensemble_fusion.py --from-config-all

# Step 5: Contrast outcomes, declare dominant default combo
cat output/ensemble/combo_comparison_*.csv

# Step 6: Dispatch orders reliant upon default combo matrix
python quantpits/scripts/order_gen.py
```

## Pipeline Architecture Mapping

| Script Scope | Intent | Input | Output |
|------|------|------|------|
| `static_train.py --full` | Train models | configs | `latest_train_records.json` |
| `brute_force_ensemble.py` | Combo Exhaustion | train records | leaderboards |
| **`ensemble_fusion.py`** | **Fusion Backtest** | **Targeted Combo sets** | **Fused Predictions + Risk Matrix** |
| `signal_ranking.py` | Top N Output | Fusion Recorders | Ranked CSV sets |
| `order_gen.py` | Target Execution | Fused Recorders + Current Pos | Buys/Sells + Multi-Model opinions |

---

## Normalization Methods

### rank (default)

Cross-sectional percentile rank normalization, output strictly **[0, 1]**. Recommended for long-only TopK strategies:

- Each model's predictions are ranked within each trading day, then mapped to [0, 1].
- Stocks not covered by a model are filled with **0.5** (abstain/neutral vote).
- Fusion uses the **union** of all model coverages (no stocks lost due to partial coverage).
- Each model gets equal voting power in equal-weight fusion.

### zscore

Classic Z-Score normalization. Preserves model "confidence" magnitude:

- Unbounded output; extreme scores from one model can dominate the fused signal.
- NaN cells (stocks not covered) remain NaN → fusion drops to **intersection** via `dropna(how='any')`.
- Suitable when you want to differentiate model conviction levels.

### OOS Analysis Consistency

`analyze_ensembles.py` automatically reads the normalization method from `run_metadata.json`, ensuring the same normalization strategy is applied to both IS and OOS data.

---

## Known Limitations (Future Work)

### Rank Granularity Mismatch Across Coverage Sizes

In rank mode, a model covering 300 stocks produces rank steps of `1/299`, while a model covering 500 stocks produces steps of `1/499`. Coarser-grained model signals get diluted by finer-grained quantization noise during averaging. Future versions may weight models by coverage breadth.

### NaN → 0.5 Abstention Assumption

In rank mode, NaN values (stocks not covered by a model) are filled with 0.5 (neutral). This assumes all models are equally "uncertain" about stocks they do not cover. When coverage is systematically biased (e.g., a model only covers large-cap stocks), filling 0.5 for small-caps may be overly optimistic or pessimistic.

### Fast Path NaN Handling Inconsistency

`brute_force_fast.py`'s `load_predictions` applies a global `.dropna()` (intersection) at merge time, while the standard path (`predict_utils.py`) preserves the union and only fills missing cells with 0.5. The same combo evaluated on different paths will produce results that are not directly comparable. The fast path may be deprecated in a future release.

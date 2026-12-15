# Project cycle execution

`python -m quantpits.scripts.run_cycle` coordinates one weekly cycle across existing actual/paper workspaces. It reuses the [account comparison](account_comparison.md) group file and native domain commands. Static producers use predict-only with explicit models and fixed fit records; this entry never starts a fit.

Keep the private project and its `cycles/` directory outside all account/provider trees. Initialize paper accounts with their existing bootstrap command first.

Actual-account cycle orders stay in `output/cycles/<project>/<cycle>/orders/`; direct legacy order_gen still defaults to `output/`. Classification, substitution analysis, the dashboard and deep_analysis discover the account's cycle orders, output top level and `data/order_history/` together. Matching uses the filename's execution date, not the cycle anchor. Preserve originals referenced by manifests/progress; analysis requires no moves, overwrites or automatic archival.

Identical byte copies count once per date/direction. Different suggestions produce a conflict. Reports accept repeatable `--suggestion-file <workspace-relative-or-absolute-path>`; APIs accept `suggestion_files=[absolute_path, ...]`. See the [analysis guide](08_ANALYSIS_GUIDE.md). Unresolved sources make order analysis incomplete. post_trade retains committed account state and records a derived classification failure/warning. Existing historical classifications are not automatically repaired. Paper/trading admission and cycle recovery identities are unchanged.

A synthetic project:

```yaml
version: 1
group: group.yaml
signals:
  shared:
    producer: live
    models: [model_a, model_b]
    fit_records: data/training_sources/selected_fit.json
    combo: chosen
    norm_method: rank
  candidate:
    producer: paper_b
    models: [model_a, model_b]
    fit_records: data/training_sources/selected_fit.json
    combo: chosen
accounts:
  live: {signal: shared}
  paper_a: {signal: shared}
  paper_b: {signal: candidate}
```

Use the unchanged comparison group schema (`name`, `members` with `id`, `kind`, `workspace`, optional `mlflow_uri` and `qlib_data_dir`). Set explicit backends and providers for execution. Each member must have a binding; each producer workspace supplies one signal group, shared by any number of consumers. Models are registry names without `@static`; the selected native combo must resolve exactly that set. Group/rule paths resolve beside the project; fit paths resolve within the producer workspace. Each child receives explicit workspace, tracking URI, provider and region, overriding inherited environment values.

## Dates and execution

Choose `since < value-through <= anchor < trade-date`. Anchor fixes prediction coverage; value-through advances old accounts; trade-date is the selected calendar session, including a non-default session. Future execution prices are not required to save a new plan.

Optional cycle inputs:

```json
{
  "fit_records": {"candidate": "data/training_sources/explicit_candidate.json"},
  "actual": {"live": {
    "settlement_bundle": "data/2024-05-13-2024-05-17-table.xlsx",
    "allow_missing_settlement": false
  }},
  "paper_cycles": {"paper_a": "paper_next_a", "paper_b": "paper_next_b"},
  "hold": [],
  "skip": []
}
```

Settlement bundles use native filenames and paths relative to the actual workspace. Omit the bundle to discover native daily files. Missing evidence waits unless the user explicitly selects the existing empty-settlement assumption. `paper_cycles` maps new plan IDs; old pending plans always settle under their original journal IDs. HOLD advances old accounts and valuations while omitting new orders/plans. Skip accepts explicit step IDs from plan; dependent steps remain waiting.

Before creating a cycle, inspect the actual post step's `settlement_preflight` in `plan`: it lists required sessions from the saved account cursor, parsed dates and row counts, missing dates, and dates selected for the empty-day assumption. A weekly filename does not prove daily coverage. Weekends and exchange holidays are excluded; an existing empty daily sheet remains valid evidence. Missing sessions put only that actual step in waiting; independent signal and paper branches can continue. Confirm that the export is complete and those dates have no trades, dividends, taxes, interest or funding changes before setting `actual.<member>.allow_missing_settlement: true` in the **new cycle inputs**. Do not make it a project default or edit a frozen request. Allowed dates remain visible as `assumed_empty_dates`; corrupt files, invalid dates and source changes still fail validation.

`plan` retains its exit-code convention and is read-only: check step statuses, not just the exit code. It creates no cycle directory, ingestion receipt or account write. Execution rechecks the evidence; readiness proves neither a fill nor an account commit. Already-current endpoints and native recovery retain their existing behavior.

Optional `fit_records` overrides only the named signals for this new cycle; other signals retain project defaults. Ordinary requests need no new field. Paths resolve inside the signal's **producer workspace**, including contained absolute paths, rather than beside the project or in a paper consumer. Use [model_source exports](01_TRAINING_GUIDE.md#preview-and-export-an-explicit-model-source) or existing legal V1/V2 files. Existing model membership, operation and direct-source checks remain; prediction copies are not newly prohibited. Plan signals and overridden prediction steps show the selection; status retains the saved request source.

Unknown signals, invalid types, empty paths and cross-workspace symlinks fail explicitly. A missing file waits only its dependent branch, without falling back to defaults or latest. The saved request binds the path, and the existing `fit_sha256` captures the first available content. Changes before freezing are rejected. Once saved as the cycle signal's `fit_records.json`, the fixed copy remains authoritative even if the original is deleted or changed. Resume/status never reselect from external inputs; independent evaluation uses that cycle's saved predictions.

Changing an override requires a new cycle ID. Keep the shared project unchanged to choose a new cycle's model source: project/group identity checks still reject configuration changes, including producers, accounts, model sets and combos. Old inputs receive no empty default field; explicit `"fit_records": {}` is part of its own new request. Before rolling code back, finish or explicitly handle cycles that have started with overrides while preserving their supporting code and frozen files. Never remove the field or change a digest to disguise an old request. Selection does not automatically switch production, settle pending plans or train models.

```bash
python -m quantpits.scripts.run_cycle plan --project /path/to/project.yaml --cycle week_one \
  --anchor 2024-05-17 --value-through 2024-05-17 --trade-date 2024-05-21 \
  --since 2024-05-10 --inputs /path/to/inputs.json
# Once workspace writes are authorized, run with the same arguments:
python -m quantpits.scripts.run_cycle run --project /path/to/project.yaml --cycle week_one \
  --anchor 2024-05-17 --value-through 2024-05-17 --trade-date 2024-05-21 \
  --since 2024-05-10 --inputs /path/to/inputs.json
python -m quantpits.scripts.run_cycle status --project /path/to/project.yaml --cycle week_one
python -m quantpits.scripts.run_cycle resume --project /path/to/project.yaml --cycle week_one
```

Plan/status create no backend, account locks or project progress. Predictions/fusion awaiting generation have no invented recorder identity. Run/resume save progress, step logs and existing comparison reports under `cycles/<id>/`. Exit codes: 0 complete/plan, 2 waiting or failed steps, 1 configuration error, 130 interruption.

## Optional complete order candidates for a new cycle

Add an explicit selection to the same inputs JSON (alongside other fields if needed):

```json
{"order_candidates": ["live"]}
```

The list must name distinct actual members of this project group. Unknown members, paper members, duplicates and wrong types fail. A selected member cannot also HOLD or skip its `<member>-new` order step; remove the selection or enable that order step. Omitting the field inserts no default. An explicit empty list is a distinct new request. Shared project settings, account configuration and paper frozen plans need no changes.

The selected member's original order invocation writes the original CSVs and `output/cycles/<project-stem>/<cycle>/orders/order_candidates.json` in its own workspace. No extra order invocation is made. Plan shows `candidate_output`; the existing step proof exposes path/digest/count and file checksums. Adoption checks the native manifest, candidate format, dates and this cycle's fixed signal identity. Resume after native completion adopts the same manifest/candidate without recomputing orders. A complete empty candidate file is valid when there is no buy target.

This adds no step or dependency on future opening observations and never runs prepare_orders automatically. Later, provide explicit current cash/holdings and cash-open observations:

```bash
python -m quantpits.scripts.prepare_orders --workspace /path/to/actual_workspace \
  --candidates output/cycles/project/new_cycle/orders/order_candidates.json \
  --observation data/current_open_observation.json --preview
```

See the [order guide](06_ORDER_GEN_GUIDE.md#save-complete-candidates-and-prepare-quantities-from-current-cash-and-cash-open-observations) for observation fields, assumed fees and uncompleted sells. Preview executes no trades, changes no account and reruns no prediction/fusion. Resume uses the selection in the saved request, not a changed external inputs file. Status detects damaged completed candidates. Old cycles remain valid without candidate files and cannot acquire this feature through edited external inputs or shared project settings; use a new cycle request.

## Sources and recovery

Standalone commands also support `static_train --anchor YYYY-MM-DD` and `order_gen --anchor YYYY-MM-DD --trade-date YYYY-MM-DD --ensemble-record-file <fixed.json>`. The explicit ensemble file retains `combos/default_combo` and may provide `predictions.<combo>.path/sha256` for cross-workspace reads. A missing selected combo fails explicitly. Omitting the new options preserves legacy defaults; `--record-file` continues to select model records.

If the signal producer uses `data_slice_mode: fixed`, `test_end_time` in `model_config.json`
must match the cycle's prediction anchor. For a missing or mismatched date, `run_cycle plan`
shows that prediction step as waiting and identifies the field. Preflight continues for independent steps.

Prediction snapshots require successful native manifests, all requested members, and native publication receipts. Records come from the original retained transaction postimage, even when latest has changed. Fusion exports the exact manifest recorder at anchor. Producers store fixed fit/prediction records, an ensemble mapping, anchor CSV and evidence under `output/cycles/<project-key>/<cycle>/<signal>/`. Consumers read these files; the coordinator never temporarily replaces `config/ensemble_records.json` to select a source. Native fusion retains its normal publication behavior.

Missing broker evidence blocks only the actual account's new orders. Independent paper accounts continue. Recovery adopts verified completed native results, resumes unfinished training under the original run/state, recovers native actual transactions and uses existing paper journals. Interrupts reach children and the parent waits for their exit. Report-only failures regenerate derived reports. Completed prediction reuse does not depend on current account cash or source-code hashes; unfinished native runs retain their exact recovery contracts.

When a paper plan reaches the journal before the project records completion, adoption checks the cycle's fixed signal file, signal workspace, `ensemble.json`, `predictions.json` and the account's market data directory. A source mismatch fails the step and retains the original plan for inspection. For plans already marked complete, the coordinator checks the saved result digest.

Use a new cycle ID for changed dates, members or sources. Existing paper plans remain frozen; use native explicit cancel when needed. Never remove native state, transactions or leases to bypass recovery.

Paper advancement saves a separate native close valuation for each trading date after the saved account frontier through `value-through`. Dates before a pending execution use the old positions; on its execution date the original cycle settles before the close valuation. No-activity and HOLD accounts still receive daily valuations. Holidays create no rows. `since` is the report baseline; historical gaps before the frontier are retained, and later positions are never used to backfill earlier values. New plans depend on every required advancement date.

Known future calendar dates may be planned while actual data waits. An unavailable calendar retains the original frontier and pending IDs until the same request can be expanded. A saved, natively validated STALE valuation with valid cached prices and a known NAV counts as a processed date; later dates advance without repairing historical quotes. Valuation steps in run/status/resume expose the native status, NAV, position prices and their dates under `valuation`, retaining the STALE flag; project progress stores only native proof references. PARTIAL or unknown NAV retains its actual gaps. Command failure, an uncommitted result or an unavailable actual session still waits or recovers while independent accounts continue. Resume adopts usable saved dates. Previously saved cycles retain their original recorded scope.

Comparison reports retain their native quality rules. A STALE comparison endpoint may still return partial, leaving the report step waiting while already processed account dates are retained.

## Reference rules

Set project `rules: dated_rules.json`, optional per-account `rules`, or `pending_rules: {original_cycle_id: dated_rules.json}`. Explicit files use native paper rule schema and are frozen when consumed.

Alternatively, `prepare_rules: normal_session.json` uses PaperMarket anchor cash closes and records observation receipts. Members must share a provider. The template must declare `reference_assumption: anchor_close_for_normal_session`, a source description, board assumptions and instrument exceptions. Existing instrument reference closes take precedence. This is an explicit normal-session assumption; missing prices retain native local handling, and whole-session data gaps wait. It does not modify market data.

For detailed differences, separately run `compare_accounts --explain` with the same group and valuation dates. The cycle produces existing financial comparison reports and native account suggestions by default.

## Compare saved model and ensemble signals

Evaluate an existing cycle without repeating prediction, fusion or trading steps:

```bash
python -m quantpits.scripts.run_cycle evaluate --project /path/to/project.yaml --cycle week_one
python -m quantpits.scripts.run_cycle evaluate --project /path/to/project.yaml --cycle week_one \
  --start-date 2024-05-13 --end-date 2024-05-17 --account 100000
```

Add `--evaluate` to an ordinary `run` or `resume` command to invoke the same capability after core
completion. Diagnostic dates and `--account` do not enter the core request identity. The default
100000 initial cash belongs to a fresh empty backtest account per signal; actual/paper cash is unchanged.
Old commands without the flag and status retain their behavior.

Each signal group reads the complete original recorder predictions selected by that cycle's fixed
predictions/ensemble snapshots and checks source identities and bytes. It neither resolves latest,
loads models nor recomputes fusion. The anchor-only signal.csv is not historical ensemble prediction.
Members and ensemble share a date window, initial cash/empty positions, strategy, frequency,
benchmark, execution price and costs. Defaults use their common saved coverage. Explicit coverage
gaps retain missing dates and original ranges instead of silently shortening a completed request.
Each signal retains its own instrument coverage. Groups display separate conditions/windows;
there is no cross-group ranking.

Every call creates a unique `cycles/<cycle>/evaluations/evaluation-*/` with top-level JSON/Markdown
and per-group result.json, comparison.md, summary.csv, signal trajectories and worker logs.
NAV starts from diagnostic cash, retaining first-period fees and drawdown from initial capital.
Qlib's native signal lag and report frequency remain in effect; saved signal bounds, first/last
report bars and sample counts are disclosed. The first bar may have no trade. These are historical
diagnostic replays, separate from continuous actual/paper NAV.

Existing YAML SigAna/PortAna still runs. This comparison does not recompute IC/RankIC or historical
labels; IC remains unevaluated and source metrics remain observations made with the original labels.
Unknown tail labels are not filled with zero. Source metrics, reports, weights and fused scores are
unchanged. This first version performs additional diagnostic backtests rather than claiming to
deduplicate all analysis.

Standalone evaluation failure returns nonzero and preserves requested groups/members. One group's
ordinary failure does not suppress others. Attached evaluation failures are nested in `evaluation`
without changing core completion or its exit semantics. Incomplete core cycles do not start attached
evaluation. Interrupts propagate. Evaluation adds no core step, progress field or recovery state machine.

# Comprehensive Analysis Module

This module exists to provide professional, multi-dimensional auditing perspectives for the quantitative system, encompassing but not limited to: individual model validity decay, marginal contribution discrepancies of fused ensembles, authentic execution slippage friction, and traditional risk evaluations mapped natively from actual capital trajectories.

The centralized entry access script operates as: `quantpits/scripts/run_analysis.py`

> Post-trade valuation analysis should first inspect date and price-basis evidence in `valuation_evidence.jsonl`. If reconciliation reports `analytics_eligibility` as `review_required` or `blocked`, an incomparable broker display price versus historical Qlib NAV must not be interpreted as strategy return, drawdown, or execution loss.

---

## I. Overview of Module Architecture

The execution controller script spawns 4 mutually disconnected component analyzers (`quantpits/scripts/analysis/`) synthesizing a fully compiled Markdown intelligence report:

1. **Single Model Performance (`single_model_analyzer.py`)**: Tracks raw predictive intensity metrics and degeneration velocity curves primarily relying upon Rank IC evaluations paired with temporally decaying T+1 through T+5 half-life projections. Sequentially reviews ICIR distributions, Decile Spread hierarchies, alongside long-only bounds isolated via exclusively Top asset subset parsing matrices (Long-only IC).
2. **Ensemble Dynamics & Correlation (`ensemble_analyzer.py`)**: Assesses spearman correlations tracing identical evaluation spans bounded cross-sectionally across logic variants. Explicitly applies empirical Leave-One-Out validation calculating strict **marginal Sharpe contributions** for each atomic submodule, concurrently assessing native metrics generated simulating basic equalized distributions bounding the holistic ensemble mechanism.
3. **Valid Micro Friction Tracing (`execution_analyzer.py`)**: Segments discrete, authenticated post-trade vectors explicitly deriving native **Delay Cost** estimates (e.g. native variance bounds resulting exclusively via closing bounds against corresponding opening gap constraints of the next trading day) parallel with mapped **Execution Slippage** estimates (deviances resulting structurally tracking gap sequences against finalized trade actions parameters). Assesses extreme temporal intraday excursions tracing MAE/MFE metric bounds explicitly.
4. **Portfolio Capital Constraints (Risk) Risk Evaluations (`portfolio_analyzer.py`)**: Aggregates trailing positional valuations mapped uniquely using native system arrays combining chronological closing net valuation values merged transparently alongside sequential transactional capital distributions bounding the fundamental `trade_log_full.csv` datasets. Computes explicitly sanitized compounding elements yielding CAGR, Absolute Returns, Risk-free (1.35%) corrected Sharpe derivations, Volatility indices, robust Drawdown scaling, discrete capitalization efficiencies bounded by Turnover constraints and Win/Loss Ratios alongside systematic cross-sectional Barra Style Exposures regression attributes.

---

## II. Primary Usage Directives

Standard utilization environments typically trigger explicitly when structural array mutations alter targeting behaviors or immediately sequential to temporal database expansions adding chronological depth traces.

### 1. Routine Exhaustive Diagnostics

```bash
cd QuantPits

# Triggers report serialization assessing comprehensive cross-logic frameworks mapped internally against stated algorithms explicitly
python quantpits/scripts/run_analysis.py \
  --models gru_Alpha158 transformer_Alpha360 TabNet_Alpha158 sfm_Alpha360 \
  --output output/analysis_report.md
```

### 2. Parameters Breakdown

| Argument Switch | Requirement Designation | Target Logic Mapping Context |
|------|-----------|------|
| `--models` | Optional | Model names such as `gru_Alpha158`; omit for portfolio and execution analysis only. |
| `--start-date` | Optional | First included date (YYYY-MM-DD). Portfolio returns include that day's return; the report states the effective sample. Defaults to available records. |
| `--end-date`| Optional | Temporal ceiling parameter bounds (YYYY-MM-DD format). Bounds inherited autonomously mapping outputs absent targets natively. |
| `--market`| Optional | Target asset scaling universe mapping targets implicitly (defaults explicitly targeted `csi300`). |
| `--output` | Optional | Forces IO persistence output routines generating exact discrete markdown file strings. Bypasses terminal exclusively printing sequences typically native defaulting absent paths. |

### Return boundaries and unknown substitution returns

Portfolio daily returns are calculated from the full valuation and cashflow history, then filtered to dates `>= --start-date` and `<= --end-date`. The start date's return is included when available. Its baseline is the preceding effective valuation record, not the preceding calendar day. The traditional return/risk section shows requested dates, the actual first and last return dates, the preceding valuation date, and sample count. Missing history or an empty sample stays unknown. Trade and execution sections retain their own date filters. Shareable reports retain date and count redaction.

Account comparison `--since` uses that date's **close** as its baseline. For synthetic Thursday, Friday, Monday and Tuesday valuations of 100, 110, 121 and 132 with no cashflow, analysis from Friday through Tuesday includes Friday's 10% return, producing 32%; comparison from Friday close through Tuesday produces 20%. To align the closing baseline, start analysis on the first actual return date after Friday (Monday here), and verify that the reported preceding valuation date is Friday. Use the observed records rather than calendar-day arithmetic. Existing return and cashflow formulas are unchanged.

Substitution impacts and related averages display finite percentages only: positive values mean Gain, negative values Loss, and actual zero Neutral. NaN, None, missing fields and infinities display N/A/Unknown, never zero. When the calculation supplies no specific cause, the report says insufficient data / pending observation rather than assuming an immature T+5 sample. The Markdown report shows aggregate measures such as missed and substitute buy counts. The dashboard plots only known returns, and deep analysis retains unknown values.

### 3. Interactive Visual Dashboard 

Alongside serialized markdown reports, the system delivers multi-dimensional visual interactions leveraging fully unified interactive arrays rendered natively through Streamlit + Plotly elements. This visual architecture seamlessly queries identical data pathways immediately extracting explicit insights highlighting execution metrics alongside multi-dimensional performance attributes explicitly tracking factor decay and style drifts seamlessly.

```bash
cd QuantPits

# Spawns visualization matrices explicitly (Accessed natively by bridging browsers evaluating http://localhost:8501 bounds)
streamlit run ui/dashboard.py
```

Operating internally bounding visual representations, developers natively govern temporal chronological windows (Start Date, End Date) alongside natively mapped Benchmark index parameters. Processing executions output explicit multi-segment architectures natively:
- **Macro Performance & Risk (Macro)**: Sequential logarithmic tracing returns bounded by underwater interactive maps mapping natively 20-day Sharpe and Alpha chronological progression indices explicitly.
- **Micro-Execution & Friction**: Scatter density evaluation matrices mapping combined MAE/MFE parameters explicitly targeting discrete chronological trade sets interactively tracking granular deviances highlighting execution anomalies and slip constraints interactively mapping sequential histogram density overlays against substitution bounds analysis explicitly.
- **Factor Exposure & Attribution**: Explicit Barra factor drift distributions evaluated utilizing dynamic rolling parameters (20-day regression matrices) distinctly mapped producing visual multi-level component representations splitting explicit Beta dependencies alongside stylistic parameters and distinct granular alpha deviances explicitly.
- **Holdings & Trade Analytics**: Concentration monitoring checks bounding singular position distributions mapping natively alongside FIFO-adjusted trade mapping logic exposing explicit granular profitability arrays structured structurally evaluating mapped day-vs-month distributions representing explicit probabilistic heat grids natively mapping empirical strategy success matrix layouts explicitly.

### 4. Rolling Analysis Dashboard

To counter the inherently obfuscated "style drift" and "gradual performance decay" vectors invisible bounding discrete end-to-end metrics exclusively, the architecture provides designated sequential rolling environments natively mapping explicit chronological intervals scaling utilizing moving window architectures mapping exclusively sequential single step environments.

1. Initially execute generation sequences mapping requested target time window parameter matrices (example matrices isolating 20 and 60 parameters distinctly):
```bash
cd QuantPits
python quantpits/scripts/run_rolling_analysis.py --windows 20 60
```

2. Follow directly executing explicit visualization rendering systems mapping targeting sequential ports uniquely:
```bash
streamlit run ui/rolling_dashboard.py --server.port 8503
```

- Target monitoring scopes explicitly encompass:
  1.  **Rolling Factor Exposure**: Dynamic environments mapping stylistic scaling tracking Liquidity (turnover/amount) matrices alongside explicit Momentum / Volatility constraints targeting deviation or concentrated parameter densities. Factor values use T-1 data (lagged one period) to prevent lookahead bias.
  2.  **Rolling Return Attribution**: Stacked evaluation rendering bounding discrete daily components dividing Beta mapping against authentic Style Alpha extraction arrays mapping isolated authentic unassociated Idiosyncratic Alpha variables strictly.

### 5. Automated Rolling Health Report

Extrapolating bounds optimizingTo further reduce the time spent manually monitoring the dashboard, the system now includes a one-click "Rolling Health Check" diagnostic tool. This script intelligently extracts and compares multi-dimensional metrics across different rolling windows (`output/rolling_metrics_{20/60}.csv`), detects anomalies, and automatically generates a Markdown summary with recommended actions.

```bash
cd QuantPits

# Notice: execution explicitly demands active sequential parameters strictly rendered natively utilizing data extraction loops chronologically mapping ahead explicitly.
python quantpits/scripts/run_rolling_analysis.py --windows 20 60
python quantpits/scripts/run_rolling_health_report.py
```
This routine triggers bounding output mapped specifically generating `output/rolling_health_report.md` structures explicitly evaluating 3-stage multi-criteria alerts native architectures dynamically mapping explicit boundary exceptions explicitly tracking:
1. **Z-Score Exclusion Boundaries (Friction limits)**: Real-time checks identifying explicitly whether immediate operational parameters suffer explicit gap constraint deviances exceeding negative parameters trailing past average 60-day scopes bounding variance distributions explicitly triggering structured system alerts natively identifying structural execution failures dynamically.
2. **Moving Average Deviances (Alpha Decay)**: Calculates utilizing 5-day explicit short intervals identifying immediate Idio Alpha collapses beneath 60-day Idio matrices explicitly mapping native algorithm degradation identifiers indicating total baseline component failure scaling trajectories directly mapped explicitly.
3. **Threshold Boundary Ruptures (Factor Drift)**: Diagnostic routines evaluating discrete stylistic matrices like Liquidity (turnover/amount) representations bounding against explicit trailing historical representations mapping exact highest bounds evaluating explicit constraint triggers identifying native market structure anomalies dynamically indicating explicit neutral mapping extraction imperatives dynamically.

### 6. Generating a Shareable Report

If you need to share the analysis report with external partners or present it publicly, use the `--shareable` flag. This option automatically redacts sensitive data.

```bash
python quantpits/scripts/run_analysis.py --models gru_Alpha158 --shareable --output output/shareable_report.md
```

**Redaction Logic**:
- **Amount Redaction**: Hides all absolute RMB values (e.g., transaction amounts, absolute slippage loss, total fees).
- **Metric Replacement**: "Total Amount" in the classification table is replaced by "Amount Pct"; Dividend amounts are replaced by "Dividend Offset as % of Total Slippage".
- **Detail Removal**: Individual stock codes, specific trade dates, and manual operation details are removed or replaced by a redaction notice.
- **Preserved Metrics**: All percentage-based metrics (CAGR, Sharpe, Rank IC, etc.) are kept as they do not reveal absolute capital scale.

---

## III. Diagnostic Interpretation & Corrective Execution Constraints

While inspecting generated `analysis_report.md` metrics, actively supervise explicit structural threshold warning matrix indicators evaluating systemic actions mapping natively across domains tracking explicitly mapping:

### 1. Core Model Efficacy (Model Quality)
- **Rank IC Mean & ICIR**:
  - **Nominal bounds**: Persistent mapping where IC > 0.035 explicitly mapping combined against bounds tracing ICIR > 0.15 identifies robust Alpha matrices generating valid outputs continuously.
  - **Correction Triggers**: Metrics explicitly generating `T+1 IC` trailing heavily indicating nominal collapses identifying explicit <0.01 parameters mapping strictly over persistent scopes require immediate exclusionary directives mapped ceasing internal dependencies immediately invoking explicit `static_train.py` target overrides explicitly mappings.
- **Decile Spread**: Identifies expected yield differentiation natively capturing Top 10% predictions evaluated inversely evaluating Bottom 10% bounds natively (measured evaluating sequential bounds natively mapping T+1 environments). Authentic robust matrices continuously highlight definitively mapped positive yields natively.
- **Long-Only IC (Top 22)**: Confines explicit validation mapping predictions utilizing strict active subsets structurally exclusively representing absolute execution parameters bounding Top instances explicitly against absolute resultant yields utilizing strict Spearman regression representations. Fractional negative outputs routinely identified bounding extreme Top segments exclusively representing extreme distribution structures identifying strictly extreme biased false preferences structurally demanding deep scrutiny bounding models mapping native negative dependencies strictly explicitly.
- **IC Decay**: Robust prediction parameters ideally decay uniformly scaling backwards mapping originating bounding extreme density peaks identifying exclusively explicit boundaries natively mapped evaluating purely explicit mapping trajectories evaluating smooth regression slopes scaling natively.

### 2. Correlation Mapping & Isolation Vectors (Ensemble Correlation)
- **Target Constraint Profile**: Spearman matrices optimally mapping natively across scopes evaluating parameters strictly identifying `0.2` mapping strictly `0.5` bounding ranges identifying highly distinct unassociated parameter logic explicitly evaluating. Bound exceptions >0.5 indicate strict identical representations indicating mapping saturation uniquely.
- **Procedural Application**: Target bounds evaluating exact output mapping `Marginal Contribution to Sharpe` exclusively identifying outputs evaluating strictly identifying instances evaluating "Drop `A` -> impact on Sharpe: `+0.2`", indicating explicit exclusionary dependencies effectively driving explicit total combination outcomes upwards explicitly validating noise suppression natively removing matrix A targeting exactly Equal parameters specifically or manually editing parameter scope exactly isolating algorithm explicitly mapping actively tracking.

### 3. Execution Dependency Constraints (Execution Friction & Path Dependency)
- **Cumulative Trace Elements (Total Friction)**: Valid robust total operational friction evaluating exact values evaluating parameters tracking bounds exclusively mapping <0.2% identify exceptional execution trajectories natively scaled.
  - **Evaluation Thresholds**: Instances identifying recurrent **Execution Slippage variables displaying gross negative ratios** (exceeding >1% limits consistently) identifies exclusively erratic extreme limits evaluating executing orders exclusively acquiring asset boundaries tracking maximum variance natively evaluating exactly native bounds explicitly demanding execution protocol constraint moderation executing strictly parameters uniquely excluding artificial ex-rights distortions generating anomalies mapping data vectors correctly mapping evaluating metrics exclusively natively mapping bounds strictly mapping precisely.
- **Absolute Value Allocations (Absolute Slippage Amount)**: Converts ratio variables generating numeric absolute RMB scaling bounds identifying execution overhead definitively tracking actual cash value loss mapping natively strictly isolating dependencies exclusively assessing single day order bounds exactly finding origin constraints exclusively exactly identifying natively explicitly generating parameters.
- **Market Liquidity Bounds (ADV Participation Rate)**: Native system logic actively monitors exact execution quantities converting parameters scaling exclusively against holistic asset native absolute daily volume transactions exactly tracking unadjusted RMB equivalent logic mapping natively exactly identifying market participation ceilings explicitly mapping exactly 0.5% averages generating negligible resistance uniquely bounding extremes natively monitoring bounding 15%-25% mapping directly indicating terminal execution market threshold ceilings definitively indicating immediate scaling limit requirements fundamentally directly bounding.
- **Explicit Friction Calculations**: Explicit evaluation mappings strictly identifying specific commission, taxation parameters dynamically injecting bounds bounding real yield elements identifying bounds extracting explicit dividend distribution variables natively evaluated creating genuine net bounds explicitly mapping explicitly natively tracking explicitly generating constraints actively generating results evaluating precisely directly extracting net impact bounds precisely tracking distinctly.
- **Execution Trajectory Deviations (Order Discrepancy & Substitution Bias)**:
  - **Substitution Bias Loss**: Bounds explicitly tracing simulated opportunity vectors matching 5-day predictive evaluation traces exclusively comparing original primary candidates natively unfulfilled evaluating explicitly bound tracking alternate acquired parameters structurally yielding absolute variance components measuring explicit execution loss generated naturally identifying boundary anomalies explicitly matching target validation requirements definitively evaluating highly constrained limit assets natively avoiding executing non-tradable assets distinctly highlighting boundary evaluation tracking distinctly metrics actively isolating tracking evaluating explicitly validating parameters evaluating natively actively generating exact mapping precisely distinguishing results generating explicitly distinctly tracking.

### 4. Holistic Capital Tracking (Return, Risk & Efficiency)

Metrics uniquely evaluated utilizing absolute validated transactional ledgers (`daily_amount_log_full.csv` alongside `trade_log_full.csv`) extracting exactly native execution constraints matching absolute cashflow removal yielding exactly precise compounding evaluation indices natively mapped: 

- **Primary Parameters (CAGR & Max Drawdown)**: Uniquely bound utilizing absolute metrics natively aligning directly corresponding execution tracking systems natively extracting values explicitly mapping bounds uniquely tracking exact vectors mapping perfectly explicitly tracking exactly if extreme deviations structurally map verify recent unparsed operational deposit vectors exclusively avoiding incorrect output bounds evaluating purely. *Sharpe constraints intrinsically apply native 1.35% (Annual) risk-free boundaries explicitly mapped evaluating strictly utilizing precise native matrices.*
- **Systematic Deviation Tracking (Relative Risk to Benchmark)**:
  - **Tracking Error (TE)**: Bounding metric explicitly generating target constraints evaluating absolute structural variance metrics distinctly identifying deviations distinctly tracing standard tracking CSI300 targets generating exact active bounds evaluating exclusively lower variables indicate tighter explicit tracking correlations mapping baseline tracking dependencies definitively evaluating exactly generating boundaries exclusively avoiding extreme risk configurations structurally isolating bounds tracking correctly.
  - **Information Ratio (IR)**: Exactly `Active Annual Outperformance / Annualized Tracking Error` isolating structurally generating absolute metrics tracing precise deviation compensation yields dynamically indicating exact structural parameters creating unique limits creating precise constraint values strictly.

- **Capital Velocity Metrics (Efficiency)**:
  - **Turnover_Rate_Annual (Yearly Reallocation Velocity)**: Native day-frequency algorithms routinely operate evaluating bounds inherently targeting 1000% - 2500% matrix bounds evaluating structural ranges mapped strictly extracting exact daily variables targeting discrete limits calculating boundaries identifying highly unstable environments demanding execution throttle configurations specifically verifying executing environments yielding alpha elimination parameters uniquely extracting evaluating limits specifically mapping identifying thresholds specifically measuring values effectively eliminating over-trading natively explicitly preventing excessive boundary mapping dynamically verifying bounds generating bounds identifying exact matrices explicitly preventing excessive trading frequencies actively mapping dynamically tracking natively limits creating precisely values strictly identifying precise results finding boundary limits exactly locating explicitly measuring preventing explicit decay accurately.

- **Performance Attribution**:
  - Builds upon the macro factor exposure regression analysis to decompose the total CAGR. **Clarification: This calculation is a rough linear engineering approximation with certain attribution residuals. It should only be used as a trend reference and cannot serve as a strict basis for risk auditing.**

### 5. Trade Classification & Manual Impact

This metric isolates and cleanly delineates actual trading logs (`trade_log`) cross-referenced against original system-generated operational rank lists (`buy/sell_suggestion`). By strictly tracking execution provenance, the analyzer prevents human intervention noise from distorting quantitative system attribution evaluations natively:

- **Classification Distribution**:
  - **SIGNAL (S)**: Direct model-initiated signals natively tracing executing assets present within recommendation ranking limitations strictly matched against the specific algorithm explicit constraints defining expected `DropN` quantities executing effectively. This validates absolute rigorous quantitative constraints strictly mapping evaluating.
  - **SUBSTITUTE (A)**: Alternative structural targets tracing matched recommendation vectors mapped uniquely situated below daily absolute ranking thresholds executing exclusively mapped compensating targets evaluating unfulfilled execution boundaries structurally mapping implicitly executing compromises dynamically mapping strictly evaluating structural substitution loss indices dynamically extracting explicitly tracking implicitly tracking effectively native limits tracking liquidity bottlenecks dynamically isolating mapping limitations exclusively precisely extracting matching specifically.
  - **MANUAL (M)**: Entirely manually intervened logic entirely outside generated recommendation constraints. For all executions processed after `2026-02-28`, executing strict exact date-match fallbacks bounding all mismatches absolutely targeting `MANUAL` mapping implicitly isolating execution natively constraints natively extracting vectors implicitly evaluating purely discretionary actions exactly identifying isolation limits mapped avoiding pollution variables natively explicitly. **All execution friction (e.g. slippage) calculations explicitly remove this parameter segment from absolute quantitative evaluations purely validating strategy isolation vectors implicitly analyzing parameters strictly filtering natively tracking explicitly avoiding distortions isolating natively explicitly mapped.**

- **Execution & Archiving Parameters**:
  - **Incremental Classification**: The Post-Trade engine actively tracks specifically processed localized intervals ensuring non-destructive safe incremental appends avoiding specifically overwriting pre-established historical manual validation entries executing entirely non-destructively.
  - **Account suggestion discovery**: Classification, substitution analysis and deep analysis share discovery of `data/order_history/`, the top level of `output/`, and `output/cycles/*/*/orders/` in the current account. History need not exist. Fusion, experiment and other account directories are excluded. The filename's trailing **execution date** controls matching; plain dates, model/ensemble prefixes and `YYYYMMDD` are supported, with direction and row order preserved.
  - Identical byte copies for the same date/direction count once. Different contents raise a conflict listing the candidates; files are never combined or chosen by modification time. Classification records include `suggestion_paths` and `suggestion_sha256`. Discrepancy results include `suggestion_sources`, with paths and hashes available in the dashboard under **Order suggestion sources**.
  - For weekly execution reviews, pass `--include-suggestion-sources` to `run_analysis.py` to append the suggestion paths and SHA-256 hashes used for each day. `--shareable` suppresses this appendix.
  - Conflicting or malformed suggestions make order analysis unresolved, rather than zero loss. The report CLI saves other sections and exits nonzero. After checking the actual source, repeat `--suggestion-file` to select one discovered file per conflicting date/direction, for example `python -m quantpits.scripts.run_analysis --suggestion-file output/cycles/<project>/<cycle>/orders/buy_suggestion_ensemble_<execution-date>.csv`. Paths may be workspace relative or absolute.
  - `ExecutionAnalyzer.analyze_order_discrepancies(order_dir, ...)` retains its explicit single-directory API. Use `workspace_root=...` for formal account analysis and `suggestion_files=[absolute_path, ...]` for explicit selection. `classify_trades(workspace_root=..., suggestion_files=[...])` follows the same contract. Unique sources require no selection.
  - post_trade classification runs after account state commits. A source conflict records a classification failure/warning without rolling back accounting. Existing classifications are not automatically recomputed; historical repair needs a separate bounded date scope and must preserve manual edits. Resuming an old successful classification does not imply recomputation. Keep cycle artifacts and manifest/progress references in place; copying to history is unnecessary.
  
- **Quantitative-Only Performance**:
  - Excludes strictly separated MANUAL trade instances targeting strictly isolated signal performance elements natively generating "What-If" algorithm isolated trajectories identifying authentic performance logic natively generating uncontaminated strategy valuations dynamically bounding metrics effectively identifying strictly isolated algorithmic parameters dynamically validating absolute isolated capability explicitly accurately defining precise limits strictly tracking natively avoiding arbitrary pollution tracking defining precise parameters explicitly extracting logic isolating performance generating results actively isolating distinctly limiting accurately identifying bounds distinctly.
  
- **Manual Trade Details**:
  - Specifically isolating transactional ledgers exposing discrete manual executions bounding exactly dates, directions, and transactional arrays implicitly isolating tracking bounding evaluating strictly analyzing subsequent performance tracking limits actively generating metrics exclusively mapping native human interference tracking results generating exactly empirical behavioral analytics natively identifying exact parameters mapping limits distinctly tracing precisely identifying accurately executing results dynamically measuring constraints mapping precisely evaluating implicitly finding actual limits identifying distinctly tracking results extracting exact parameters natively explicitly capturing explicit tracking.

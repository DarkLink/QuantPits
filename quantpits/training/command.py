"""Plan-first command boundary shared by static and CPCV training."""

from __future__ import annotations

import argparse
import json
import re
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import yaml

from quantpits.runtime import (
    CommandPlan,
    CommandStep,
    InputRef,
    OutputRef,
    StateRef,
    command_plan_to_public_dict,
    fingerprint_command_plan,
    render_command_plan,
)
from quantpits.training.errors import (
    TrainingDatePolicyError, TrainingPlanError, TrainingStateConflictError,
)
from quantpits.training.record_repository import TrainingRecordBaseline, TrainingRecordRepository
from quantpits.training.records import TrainingRecordSnapshot, snapshot_from_dict
from quantpits.training.research import PreparedResearchConfig, prepare_research_config
from quantpits.training.state import TrainingStateRepository
from quantpits.utils.workspace import WorkspaceContext, fingerprint_file

FAMILIES = ("static", "cpcv")
ACTIONS = ("full", "incremental", "predict_only")


@dataclass(frozen=True)
class TrainingRunOptions:
    family: str
    action: str
    models: Tuple[str, ...] = ()
    algorithm: Optional[str] = None
    dataset: Optional[str] = None
    market: Optional[str] = None
    tag: Optional[str] = None
    all_enabled: bool = False
    skip: Tuple[str, ...] = ()
    resume: bool = False
    source_records: str = "latest_train_records.json"
    experiment_name: Optional[str] = None
    no_pretrain: bool = False
    cache_size_mb: Optional[int] = None
    explain_plan: bool = False
    json_plan: bool = False
    no_manifest: bool = False
    run_id: Optional[str] = None
    anchor: Optional[str] = None
    research_config: Optional[str] = None

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise TrainingPlanError("unsupported training family")
        if self.action not in ACTIONS:
            raise TrainingPlanError("unsupported training action")
        if self.research_config is not None and self.family != "static":
            raise TrainingPlanError("--research-config is supported only for static training")
        if self.cache_size_mb is not None and self.cache_size_mb < 0:
            raise TrainingPlanError("cache size must be non-negative")
        if self.resume and self.action not in ("incremental", "predict_only"):
            raise TrainingPlanError(
                "resume is supported only for incremental or predict-only training"
            )
        if self.run_id is not None and not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$", self.run_id):
            raise TrainingPlanError("run id must use safe filename characters")
        if self.action != "full" and not (
            self.models or self.algorithm or self.dataset or self.market or self.tag or self.all_enabled
        ):
            raise TrainingPlanError("select models with --models, --all-enabled, or a filter")


@dataclass(frozen=True)
class TrainingTarget:
    key: str
    model_name: str
    family: str
    workflow_path: str
    workflow_fingerprint: str
    selected_by: Tuple[str, ...]


@dataclass(frozen=True)
class RequestedDatePolicy:
    mode: str
    configured_anchor: Optional[str]
    resolution: str


@dataclass(frozen=True)
class PreparedResumeState:
    run_id: str
    schema_version: int
    state_fingerprint: str
    family: str
    action: str
    target_keys: Tuple[str, ...]
    phase: str
    source_identities: Tuple[Tuple[str, str, str, str], ...] = ()


@dataclass(frozen=True)
class PreparedTrainingRun:
    ctx: WorkspaceContext
    options: TrainingRunOptions
    cli_args: Tuple[str, ...]
    targets: Tuple[TrainingTarget, ...]
    plan: CommandPlan
    plan_fingerprint: str
    input_fingerprints: Mapping[str, Optional[str]]
    source_snapshot: Optional[TrainingRecordSnapshot]
    current_snapshot: TrainingRecordSnapshot
    current_record_baseline: TrainingRecordBaseline
    date_policy: RequestedDatePolicy
    resume_state: Optional[PreparedResumeState] = None
    research_config: Optional[PreparedResearchConfig] = None

    @property
    def anchor_resolution(self) -> str:
        return self.date_policy.resolution


def _contained(ctx: WorkspaceContext, value: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = ctx.root / candidate
    candidate = candidate.expanduser().resolve()
    try:
        candidate.relative_to(ctx.root.resolve())
    except ValueError as exc:
        raise TrainingPlanError("training input path must stay inside workspace") from exc
    return candidate


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrainingPlanError("required training JSON is missing or invalid: %s" % path.name) from exc
    if not isinstance(value, dict):
        raise TrainingPlanError("training JSON root must be an object: %s" % path.name)
    return value


def _registry(ctx: WorkspaceContext) -> Mapping[str, Mapping[str, Any]]:
    path = ctx.config_path("model_registry.yaml")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise TrainingPlanError("model registry is missing or invalid") from exc
    models = value.get("models", value)
    if not isinstance(models, dict):
        raise TrainingPlanError("model registry must contain a models mapping")
    return models


def _selected_models(options: TrainingRunOptions, registry) -> Tuple[Tuple[str, Mapping[str, Any], Tuple[str, ...]], ...]:
    requested = set(options.models)
    skipped = set(options.skip)
    selected = []
    for name, raw in registry.items():
        info = raw if isinstance(raw, dict) else {}
        reasons = []
        if options.action == "full" or options.all_enabled:
            if not info.get("enabled", False):
                continue
            reasons.append("enabled")
        elif requested:
            if name not in requested:
                continue
            reasons.append("models")
        else:
            checks = (
                ("algorithm", options.algorithm),
                ("dataset", options.dataset),
                ("market", options.market),
            )
            if any(
                value and str(info.get(field, "")).lower() != str(value).lower()
                for field, value in checks
            ):
                continue
            if options.tag and options.tag.lower() not in tuple(str(item).lower() for item in info.get("tags", ())):
                continue
            reasons.extend(field for field, value in checks if value)
            if options.tag:
                reasons.append("tag")
        if name in skipped:
            continue
        selected.append((name, info, tuple(reasons or ("selection",))))
    missing = requested.difference(name for name, _, _ in selected).difference(skipped)
    if missing:
        raise TrainingPlanError("unknown or unavailable model selection: %s" % ", ".join(sorted(missing)))
    if not selected:
        raise TrainingPlanError("training plan selected no models")
    return tuple(selected)


def _workflow_path(ctx: WorkspaceContext, value: str) -> Path:
    candidate = Path(value)
    candidates = [ctx.root / candidate, ctx.config_dir / candidate]
    for path in candidates:
        resolved = path.resolve()
        try:
            resolved.relative_to(ctx.root.resolve())
        except ValueError:
            continue
        if resolved.is_file():
            return resolved
    raise TrainingPlanError("workflow file is missing inside workspace: %s" % candidate.name)


def _run_id(options: TrainingRunOptions) -> str:
    return options.run_id or "training-%s" % uuid.uuid4().hex[:12]


def _requested_date_policy(model_config: Mapping[str, Any], anchor=None) -> RequestedDatePolicy:
    mode = "explicit_anchor" if anchor is not None else str(model_config.get("train_date_mode", "last_trade_date"))
    if mode == "last_trade_date":
        return RequestedDatePolicy(mode, None, "deferred_to_qlib_calendar")
    value = anchor if anchor is not None else model_config.get("current_date")
    field = "anchor" if anchor is not None else "model_config.current_date"
    if not isinstance(value, str):
        raise TrainingDatePolicyError("configured training date requires %s" % field)
    try:
        if datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d") != value:
            raise ValueError("non-canonical model date")
    except ValueError as exc:
        raise TrainingDatePolicyError("%s must be YYYY-MM-DD" % field) from exc
    return RequestedDatePolicy(mode, value, "explicit" if anchor is not None else "configured")


def prepare_training_run(
    *, ctx: WorkspaceContext, options: TrainingRunOptions, cli_args: Tuple[str, ...] = ()
) -> PreparedTrainingRun:
    if options.json_plan and not options.explain_plan:
        options = replace(options, explain_plan=True)
    cli_args = tuple(str(value).replace(str(ctx.root), "<workspace>") for value in cli_args)
    registry_path = ctx.config_path("model_registry.yaml")
    model_config_path = ctx.config_path("model_config.json")
    model_config = _read_json(model_config_path)
    date_policy = _requested_date_policy(model_config, options.anchor)
    if (
        options.family == "static"
        and options.action == "predict_only"
        and options.anchor is not None
        and model_config.get("data_slice_mode") == "fixed"
    ):
        end = model_config.get("test_end_time")
        if end != options.anchor:
            raise TrainingDatePolicyError(
                f"model_config.test_end_time must match --anchor {options.anchor} "
                f"for static predict-only with fixed dates (got {end!r})"
            )
    registry = _registry(ctx)
    selected = _selected_models(options, registry)
    suffix = "cpcv" if options.family == "cpcv" else "static"
    targets = []
    fingerprints = {
        "config/model_registry.yaml": fingerprint_file(registry_path),
        "config/model_config.json": fingerprint_file(model_config_path),
    }
    input_refs = [
        InputRef("config/model_registry.yaml", kind="config", fingerprint=fingerprints["config/model_registry.yaml"]),
        InputRef("config/model_config.json", kind="config", fingerprint=fingerprints["config/model_config.json"]),
    ]
    research_config = None
    if options.research_config is not None:
        research_config = prepare_research_config(ctx, _contained(ctx, options.research_config))
        fingerprints[research_config.path] = research_config.fingerprint
        input_refs.append(InputRef(
            research_config.path, kind="config", fingerprint=research_config.fingerprint,
            description="explicit research strategy/backtest; cash from backtest.account",
        ))
    for name, info, reasons in selected:
        workflow = _workflow_path(ctx, str(info.get("yaml_file", "")))
        relative = workflow.relative_to(ctx.root).as_posix()
        digest = fingerprint_file(workflow)
        fingerprints[relative] = digest
        input_refs.append(InputRef(relative, kind="config", fingerprint=digest))
        targets.append(TrainingTarget(
            key="%s@%s" % (name, suffix), model_name=name, family=options.family,
            workflow_path=relative, workflow_fingerprint=digest, selected_by=reasons,
        ))

    source_snapshot = None
    source_identities = []
    warnings = []
    current_repo = TrainingRecordRepository.for_workspace(ctx)
    try:
        current_snapshot, current_baseline = current_repo.inspect_readonly()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise TrainingPlanError("current training record violates its declared schema") from exc
    current_fp = current_baseline.file_fingerprint
    fingerprints["latest_train_records.json"] = current_fp
    input_refs.append(InputRef(
        "latest_train_records.json", kind="record", fingerprint=current_fp,
        required=False, description="current publication baseline",
    ))
    resume_state = None
    if options.resume:
        state_path = ctx.data_path("run_state.json")
        try:
            persisted, state_baseline = TrainingStateRepository(state_path).inspect_readonly()
        except (OSError, ValueError, TypeError, KeyError, TrainingStateConflictError) as exc:
            raise TrainingPlanError("resume state is missing, unsupported, or invalid") from exc
        if persisted is None or state_baseline.fingerprint is None:
            raise TrainingPlanError("resume requested but no training state exists")
        if persisted.family != options.family or persisted.action != options.action:
            raise TrainingPlanError("resume state belongs to another training command")
        if options.run_id is not None and options.run_id != persisted.run_id:
            raise TrainingPlanError("explicit run id differs from persisted resume state")
        planned_target_keys = tuple(target.key for target in targets)
        if planned_target_keys != persisted.target_keys:
            raise TrainingPlanError("resume target selection differs from persisted state")
        options = replace(options, run_id=persisted.run_id)
        state_fp = state_baseline.fingerprint
        source_identities = []
        if persisted.action == "predict_only":
            for key in persisted.target_keys:
                outcome = persisted.outcomes.get(key, {})
                source = (
                    outcome.get("source_recorder_id"),
                    outcome.get("source_experiment_name"),
                    outcome.get("source_operation"),
                )
                if any(value is not None for value in source):
                    if not all(isinstance(value, str) and value for value in source):
                        raise TrainingPlanError(
                            "persisted predict-only source identity is incomplete"
                        )
                    source_identities.append((key,) + source)
        resume_state = PreparedResumeState(
            persisted.run_id, persisted.schema_version, state_fp, persisted.family,
            persisted.action, persisted.target_keys, persisted.phase,
            tuple(source_identities),
        )
        fingerprints["data/run_state.json"] = state_fp
        input_refs.append(InputRef(
            "data/run_state.json", kind="state", fingerprint=state_fp,
            required=True, description="persisted logical run identity",
        ))
    if options.action == "predict_only":
        source_path = _contained(ctx, options.source_records)
        source_data = _read_json(source_path)
        try:
            source_snapshot = snapshot_from_dict(source_data)
        except (TypeError, ValueError, KeyError) as exc:
            raise TrainingPlanError("source training record violates its declared schema") from exc
        source_rel = source_path.relative_to(ctx.root).as_posix()
        source_fp = fingerprint_file(source_path)
        fingerprints[source_rel] = source_fp
        source_ref = InputRef(
            source_rel, kind="record", fingerprint=source_fp, required=True,
            description="predict-only source records",
        )
        matching_ref = next(
            (index for index, item in enumerate(input_refs) if item.path == source_rel), None
        )
        if matching_ref is None:
            input_refs.append(source_ref)
        else:
            input_refs[matching_ref] = InputRef(
                source_rel, kind="record", fingerprint=source_fp, required=True,
                description="current publication baseline and predict-only source records",
            )
        if "schema_version" not in source_data:
            warnings.append("source training record uses legacy V1 identity")
        available = source_snapshot.entry_map
        missing = [target.key for target in targets if target.key not in available]
        if missing:
            raise TrainingPlanError("source training record is missing selected models: %s" % ", ".join(missing))
        source_identities = [
            {
                "target_key": target.key,
                "recorder_id": available[target.key].recorder_id,
                "experiment_name": available[target.key].experiment_name,
                "operation": available[target.key].operation,
                "status": available[target.key].status,
            }
            for target in targets
        ]

    run_id = _run_id(options)
    command = "%s_train" % ("cv" if options.family == "cpcv" else "static")
    manifest_rel = "output/manifests/%s/%s.json" % (command, run_id)
    outputs = [OutputRef("latest_train_records.json", kind="record", description="verified current recorder registry", overwrite=True)]
    if not options.no_manifest:
        outputs.append(OutputRef(manifest_rel, kind="manifest", overwrite=True))
    steps = (
        CommandStep("resolve-calendar-and-dates", "resolve exact train/test windows after Qlib initialization", expensive=True),
        CommandStep("prepare-output-experiment", "verify or create the workspace-contained writer experiment before model work"),
        CommandStep("initialize-handler-cache", "prepare reusable handler cache", can_skip=options.cache_size_mb == 0, skip_reason="disabled" if options.cache_size_mb == 0 else ""),
        CommandStep("resolve-source-recorders", "verify per-model source recorder identity", can_skip=options.action != "predict_only", skip_reason="not predict-only" if options.action != "predict_only" else ""),
        CommandStep("train-or-predict-targets", "execute %d deterministic target(s)" % len(targets), expensive=True),
        CommandStep("verify-output-recorders", "verify persisted prediction coverage and workspace lineage"),
        CommandStep("prepare-publication", "stage record and performance postimages with durable intent"),
        CommandStep("commit-publication", "commit and verify the recoverable current-output bundle"),
        CommandStep("write-manifest", "write truthful run manifest", can_skip=options.no_manifest, skip_reason="--no-manifest" if options.no_manifest else ""),
        CommandStep("write-operator-log", "link operator log to plan and manifest"),
    )
    plan = CommandPlan(
        command=command, workspace=ctx.root.name, run_id=run_id,
        mode="%s:%s" % (options.family, options.action), args=cli_args,
        inputs=tuple(input_refs), outputs=tuple(outputs),
        states=(
            StateRef("data/run_state.json", "read_write", "locked V3 resume and publication state"),
            StateRef("data/locks/training_execution.lock", "read_write", "workspace execution lease"),
            StateRef("data/training_transactions/<run_id>/", "read_write", "publication intent and receipt"),
            StateRef("data/training_attempts/<run_id>/", "read_write", "exact-byte audit of proven resolution failures"),
        ),
        steps=steps, config_fingerprints=dict(sorted(
            (key, value) for key, value in fingerprints.items() if value is not None
        )),
        warnings=tuple(warnings), metadata={
            "family": options.family, "action": options.action,
            "target_keys": [item.key for item in targets],
            "target_count": len(targets), "anchor_resolution": date_policy.resolution,
            "configured_anchor": date_policy.configured_anchor,
            "current_record_fingerprint": current_fp,
            "publication_policy": "overwrite_all" if options.action == "full" else "merge_successes",
            "output_experiment_name": options.experiment_name,
            "no_pretrain": options.no_pretrain,
            "cache_size_mb": options.cache_size_mb,
            "resume": options.resume,
            "resume_identity_source": "persisted_state" if resume_state else None,
            "performance_path_pattern": "output/model_performance[_cpcv]_<anchor>.json",
            "execution_lease": "data/locks/training_execution.lock",
            "publication_journal": "data/training_transactions/<run_id>/",
            "source_record_keys": [item.key for item in source_snapshot.entries] if source_snapshot else [],
            "source_identities": source_identities,
            **({"research_config": research_config.description()} if research_config is not None else {}),
        },
    )
    plan_fingerprint = fingerprint_command_plan(plan)
    return PreparedTrainingRun(
        ctx=ctx, options=options, cli_args=cli_args, targets=tuple(targets), plan=plan,
        plan_fingerprint=plan_fingerprint, input_fingerprints=fingerprints,
        source_snapshot=source_snapshot, current_snapshot=current_snapshot,
        current_record_baseline=current_baseline, date_policy=date_policy,
        resume_state=resume_state,
        research_config=research_config,
    )


def prepared_plan_json(prepared: PreparedTrainingRun) -> dict:
    return {"schema_version": 1, "plan_fingerprint": prepared.plan_fingerprint, "plan": command_plan_to_public_dict(prepared.plan)}


def render_prepared_plan(prepared: PreparedTrainingRun) -> str:
    rendered = "%s\n\nPlan fingerprint: %s" % (render_command_plan(prepared.plan), prepared.plan_fingerprint)
    if prepared.research_config is not None:
        rendered += "\nResearch config: %s\nResearch conditions: %s" % (
            prepared.research_config.path, prepared.research_config.content_json)
    return rendered


def options_from_namespace(args: argparse.Namespace, family: str) -> TrainingRunOptions:
    action = "predict_only" if getattr(args, "predict_only", False) else (
        "full" if getattr(args, "full", False) else "incremental"
    )
    csv = lambda value: tuple(item.strip() for item in (value or "").split(",") if item.strip())
    return TrainingRunOptions(
        family=family, action=action, models=csv(getattr(args, "models", None)),
        algorithm=getattr(args, "algorithm", None), dataset=getattr(args, "dataset", None),
        market=getattr(args, "market", None), tag=getattr(args, "tag", None),
        all_enabled=bool(
            getattr(args, "all_enabled", False)
            or (getattr(args, "predict_only", False) and getattr(args, "full", False))
        ), skip=csv(getattr(args, "skip", None)),
        resume=bool(getattr(args, "resume", False)),
        source_records=getattr(args, "source_records", "latest_train_records.json"),
        experiment_name=getattr(args, "experiment_name", None),
        no_pretrain=bool(getattr(args, "no_pretrain", False)),
        cache_size_mb=getattr(args, "cache_size", None),
        explain_plan=bool(getattr(args, "explain_plan", False) or getattr(args, "dry_run", False)),
        json_plan=bool(getattr(args, "json_plan", False)),
        no_manifest=bool(getattr(args, "no_manifest", False)), run_id=getattr(args, "run_id", None),
        anchor=getattr(args, "anchor", None),
        research_config=getattr(args, "research_config", None),
    )

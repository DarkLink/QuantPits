"""Planning helpers for ensemble_fusion runtime dry-runs and manifests."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from quantpits.config_contracts.core import WorkspaceValidationResult
from quantpits.config_contracts.runtime_bridge import input_refs_from_validation
from quantpits.runtime import CommandPlan, CommandStep, InputRef, OutputRef, StateRef, generate_run_id
from quantpits.utils.ensemble_utils import (
    FAMILY_RERANK,
    FamilyRerankSpec,
    get_default_combo,
    parse_ensemble_config,
    parse_family_rerank,
)
from quantpits.utils.model_keys import resolve_model_key
from quantpits.utils.workspace import WorkspaceContext, fingerprint_file


class EnsemblePlanError(ValueError):
    """Raised when an ensemble fusion plan cannot be constructed."""


class MissingComboModelError(EnsemblePlanError):
    """Raised when any declared combo member cannot resolve exactly."""


@dataclass(frozen=True)
class ResolvedCombo:
    name: str | None
    models: tuple[str, ...]
    method: str
    declared_models: tuple[str, ...] = ()
    manual_weights: str | None = None
    is_default: bool = False
    enabled: bool = True
    source: str = ""
    warnings: tuple[str, ...] = ()
    family_rerank: FamilyRerankSpec | None = None


def _split_models(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _resolve_models(
    names: Iterable[str],
    *,
    train_records: dict,
    default_mode: str | None,
    warning_prefix: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    models_dict = train_records.get("models", {})
    resolved: list[str] = []
    warnings: list[str] = []
    for name in names:
        full_key = resolve_model_key(name, models_dict, default_mode)
        if full_key:
            resolved.append(full_key)
        else:
            warnings.append(f"{warning_prefix} model '{name}' was not found in train records")
    return tuple(resolved), tuple(warnings)


def _resolve_models_strict(
    names: Iterable[str], *, train_records: dict, default_mode: str | None, label: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    declared = tuple(names)
    resolved, warnings = _resolve_models(
        declared, train_records=train_records, default_mode=default_mode, warning_prefix=label
    )
    if warnings:
        missing = ", ".join(item.rsplit("'", 2)[1] for item in warnings)
        raise MissingComboModelError(f"{label} has unresolved model(s): {missing}")
    if len(set(declared)) != len(declared):
        raise EnsemblePlanError(f"{label} contains duplicate model names")
    return declared, resolved


def _method_for_default_combo(args: argparse.Namespace, combo_cfg: dict) -> str:
    method = combo_cfg.get("method", "equal")
    if getattr(args, "method", "equal") != "equal":
        method = args.method
    return method


def _resolve_combo_members(cfg, *, train_records, default_mode, label):
    try:
        family = parse_family_rerank(cfg)
    except ValueError as exc:
        raise EnsemblePlanError(f"{label}: {exc}") from exc
    if family is None:
        declared, resolved = _resolve_models_strict(
            cfg.get("models", []), train_records=train_records, default_mode=default_mode, label=label
        )
        return declared, resolved, None

    declared, resolved = _resolve_models_strict(
        family.models, train_records=train_records, default_mode=default_mode, label=label
    )
    if len(set(resolved)) != len(resolved):
        raise EnsemblePlanError(f"{label} groups contain a duplicate resolved model")
    if "models" in cfg:
        _, explicit = _resolve_models_strict(
            cfg["models"], train_records=train_records, default_mode=default_mode, label=label
        )
        if set(explicit) != set(resolved) or len(set(explicit)) != len(explicit):
            raise EnsemblePlanError(f"{label} models must match the resolved group members")
    canonical = dict(zip(declared, resolved))
    groups = tuple((name, tuple(canonical[model] for model in members)) for name, members in family.groups)
    return declared, resolved, FamilyRerankSpec(groups, family.weights)


def resolve_ensemble_combos(
    *,
    args: argparse.Namespace,
    train_records: dict,
    ensemble_config: dict,
) -> tuple[ResolvedCombo, ...]:
    """Resolve CLI/config ensemble combo selection without touching Qlib."""

    cli_training_mode = getattr(args, "training_mode", None)

    if getattr(args, "models", None):
        if getattr(args, "method", "equal") == FAMILY_RERANK:
            raise EnsemblePlanError("family_rerank requires a configured combo with groups")
        declared, resolved = _resolve_models_strict(
            _split_models(args.models),
            train_records=train_records,
            default_mode=cli_training_mode,
            label="CLI",
        )
        if not resolved:
            raise EnsemblePlanError("No valid models were resolved from --models")
        return (
            ResolvedCombo(
                name=None,
                declared_models=declared,
                models=resolved,
                method=getattr(args, "method", "equal"),
                manual_weights=getattr(args, "weights", None),
                is_default=True,
                source="models",
            ),
        )

    combos, _global_config = parse_ensemble_config(ensemble_config)

    if getattr(args, "combo", None):
        combo_name = args.combo
        if combo_name not in combos:
            available = ", ".join(combos.keys()) or "<none>"
            raise EnsemblePlanError(
                f"combo '{combo_name}' was not found in ensemble_config.json "
                f"(available: {available})"
            )
        cfg = combos[combo_name]
        enabled = cfg.get("enabled", True)
        if not isinstance(enabled, bool):
            raise EnsemblePlanError(f"combo '{combo_name}' enabled must be boolean")
        if not enabled and not getattr(args, "include_disabled_combos", False):
            raise EnsemblePlanError(
                f"combo '{combo_name}' is disabled; use --include-disabled-combos for research execution"
            )
        combo_mode = cfg.get("training_mode", cli_training_mode)
        declared, resolved, family = _resolve_combo_members(
            cfg,
            train_records=train_records,
            default_mode=combo_mode,
            label=f"combo '{combo_name}'",
        )
        if not resolved:
            raise EnsemblePlanError(f"No valid models were resolved from combo '{combo_name}'")
        return (
            ResolvedCombo(
                name=combo_name,
                declared_models=declared,
                models=resolved,
                method=cfg.get("method", "equal"),
                manual_weights=None,
                is_default=bool(cfg.get("default", False)),
                enabled=enabled,
                source="combo",
                family_rerank=family,
            ),
        )

    if getattr(args, "from_config_all", False):
        if not combos:
            raise EnsemblePlanError("ensemble_config.json does not define any combos")
        resolved_combos = []
        for name, cfg in combos.items():
            enabled = cfg.get("enabled", True)
            if not isinstance(enabled, bool):
                raise EnsemblePlanError(f"combo '{name}' enabled must be boolean")
            if cfg.get("default", False) and not enabled:
                raise EnsemblePlanError(f"combo '{name}' is disabled and cannot be the default")
            if not enabled and not getattr(args, "include_disabled_combos", False):
                continue
            combo_mode = cfg.get("training_mode", cli_training_mode)
            declared, resolved, family = _resolve_combo_members(
                cfg,
                train_records=train_records,
                default_mode=combo_mode,
                label=f"combo '{name}'",
            )
            resolved_combos.append(
                ResolvedCombo(
                    name=name,
                    declared_models=declared,
                    models=resolved,
                    method=cfg.get("method", "equal"),
                    manual_weights=None,
                    is_default=bool(cfg.get("default", False)),
                    enabled=enabled,
                    source="from-config-all",
                    family_rerank=family,
                )
            )
        if not any(combo.models for combo in resolved_combos):
            raise EnsemblePlanError("No valid models were resolved from ensemble_config.json")
        return tuple(resolved_combos)

    if getattr(args, "from_config", False):
        enabled_combos = {name: cfg for name, cfg in combos.items() if cfg.get("enabled", True)}
        defaults = [(name, cfg) for name, cfg in enabled_combos.items() if cfg.get("default", False)]
        if len(defaults) != 1:
            raise EnsemblePlanError("ensemble_config.json must define exactly one enabled default combo")
        default_name, default_cfg = defaults[0]
        if not default_cfg:
            raise EnsemblePlanError("ensemble_config.json does not define a default combo")
        combo_mode = default_cfg.get("training_mode", cli_training_mode)
        declared, resolved, family = _resolve_combo_members(
            default_cfg,
            train_records=train_records,
            default_mode=combo_mode,
            label="default combo",
        )
        if not resolved:
            raise EnsemblePlanError("No valid models were resolved from the default combo")
        method = _method_for_default_combo(args, default_cfg)
        manual_weights = getattr(args, "weights", None)
        if family and (method != FAMILY_RERANK or manual_weights is not None):
            raise EnsemblePlanError("family_rerank cannot use a CLI method or weights override")
        return (
            ResolvedCombo(
                name=default_name,
                declared_models=declared,
                models=resolved,
                method=method,
                manual_weights=manual_weights,
                is_default=True,
                enabled=True,
                source="from-config",
                family_rerank=family,
            ),
        )

    raise EnsemblePlanError("Specify --models, --from-config, --from-config-all, or --combo")


def _display_path(ctx: WorkspaceContext, path: str | Path) -> str:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ctx.path(candidate.as_posix())
    try:
        return candidate.resolve().relative_to(ctx.root).as_posix()
    except ValueError:
        return candidate.as_posix()


def _record_input_ref(ctx: WorkspaceContext, record_file: str) -> InputRef:
    display = _display_path(ctx, record_file)
    path = ctx.path(record_file) if not Path(record_file).is_absolute() else Path(record_file)
    fingerprint = fingerprint_file(path) if path.exists() else None
    return InputRef(
        path=display,
        kind="record",
        fingerprint=fingerprint,
        required=path.exists(),
        description="train records",
    )


def _dedupe_inputs(refs: Iterable[InputRef]) -> tuple[InputRef, ...]:
    deduped: dict[str, InputRef] = {}
    for ref in refs:
        if ref.path not in deduped or (deduped[ref.path].kind == "config" and ref.kind != "config"):
            deduped[ref.path] = ref
    return tuple(deduped.values())


def _mode_from_args(args: argparse.Namespace) -> str:
    if getattr(args, "models", None):
        return "models"
    if getattr(args, "combo", None):
        return "combo"
    if getattr(args, "from_config_all", False):
        return "from-config-all"
    if getattr(args, "from_config", False):
        return "from-config"
    return ""


def _plan_steps(args: argparse.Namespace) -> tuple[CommandStep, ...]:
    steps = [
        CommandStep("validate-configs", "validate workspace configuration contracts"),
        CommandStep("resolve-combos", "resolve ensemble combos and model record keys"),
        CommandStep("load-predictions", "load selected model predictions from Qlib recorders", expensive=True),
        CommandStep("filter-window", "filter prediction dates by CLI window options"),
        CommandStep("correlation-analysis", "write model correlation matrix"),
        CommandStep("calculate-weights", "calculate ensemble weights"),
        CommandStep("fuse-signals", "compute ensemble scores"),
        CommandStep("save-predictions", "save ensemble predictions to recorder and optional CSV", expensive=True),
    ]
    if getattr(args, "no_backtest", False):
        steps.append(CommandStep("backtest", "run Qlib backtest", expensive=True, can_skip=True, skip_reason="--no-backtest"))
        steps.append(CommandStep("risk-analysis", "generate risk reports and leaderboard", can_skip=True, skip_reason="--no-backtest"))
    else:
        steps.append(CommandStep("backtest", "run Qlib backtest", expensive=True))
        steps.append(CommandStep("risk-analysis", "generate risk reports and leaderboard"))
    if getattr(args, "no_charts", False) or getattr(args, "no_backtest", False):
        reason = "--no-charts" if getattr(args, "no_charts", False) else "--no-backtest"
        steps.append(CommandStep("charts", "generate ensemble charts", can_skip=True, skip_reason=reason))
    else:
        steps.append(CommandStep("charts", "generate ensemble charts"))
    if getattr(args, "detailed_analysis", False):
        steps.append(CommandStep("detailed-analysis", "generate detailed backtest analysis", expensive=True))
    steps.append(CommandStep("loo-contribution", "calculate leave-one-out model contribution"))
    if getattr(args, "no_backtest", False):
        steps.append(CommandStep("fusion-ledger", "append fusion run ledger", can_skip=True, skip_reason="--no-backtest"))
    else:
        steps.append(CommandStep("fusion-ledger", "append fusion run ledger"))
    if getattr(args, "no_manifest", False):
        steps.append(CommandStep("write-manifest", "write run manifest", can_skip=True, skip_reason="--no-manifest"))
    else:
        steps.append(CommandStep("write-manifest", "write run manifest"))
    return tuple(steps)


def _plan_outputs(args: argparse.Namespace, run_id: str) -> tuple[OutputRef, ...]:
    output_dir = getattr(args, "output_dir", "output/ensemble")
    refs = [
        OutputRef(f"{output_dir}/correlation_matrix_<combo>_<anchor_date>.csv", kind="report", overwrite=True),
        OutputRef(f"{output_dir}/ensemble_fusion_config_<combo>_<anchor_date>.json", kind="report", overwrite=True),
        OutputRef(f"{output_dir}/leaderboard_<combo>_<anchor_date>.csv", kind="report", overwrite=True),
        OutputRef(f"{output_dir}/model_contribution_<combo>_<anchor_date>.json", kind="report", overwrite=True),
    ]
    if not getattr(args, "no_charts", False) and not getattr(args, "no_backtest", False):
        refs.extend(
            [
                OutputRef(
                    f"{output_dir}/ensemble_nav_<combo>_<anchor_date>.png",
                    kind="report",
                    overwrite=True,
                ),
                OutputRef(
                    f"{output_dir}/ensemble_weights_<combo>_<anchor_date>.png",
                    kind="report",
                    overwrite=True,
                ),
            ]
        )
    if getattr(args, "save_csv", False):
        prediction_dir = getattr(args, "prediction_dir", None) or "output/predictions"
        refs.append(
            OutputRef(
                f"{prediction_dir}/ensemble_<combo>_<anchor_date>.csv",
                kind="prediction",
                overwrite=True,
            )
        )
    if not getattr(args, "no_manifest", False):
        refs.append(
            OutputRef(
                f"output/manifests/ensemble_fusion/{run_id}.json",
                kind="manifest",
                overwrite=True,
            )
        )
    return tuple(refs)


def _plan_states(args: argparse.Namespace) -> tuple[StateRef, ...]:
    states = [
        StateRef("config/ensemble_records.json", action="read_write", description="ensemble recorder mapping"),
        StateRef("mlflow", action="read_write", description="prediction recorder outputs"),
    ]
    if not getattr(args, "no_backtest", False):
        states.append(
            StateRef("data/fusion_run_ledger.jsonl", action="write", description="fusion run ledger")
        )
    return tuple(states)


def _validation_warnings(result: WorkspaceValidationResult | None) -> tuple[str, ...]:
    if result is None:
        return ()
    warnings = []
    for message in result.messages:
        if message.severity != "info":
            warnings.append(f"{message.severity}: {message.path}: {message.message}")
    return tuple(warnings)


def _combo_metadata(combos: Sequence[ResolvedCombo]) -> list[dict[str, Any]]:
    return [
        {
            "name": combo.name,
            "declared_models": list(combo.declared_models or combo.models),
            "resolved_models": list(combo.models),
            "models": list(combo.models),
            "method": combo.method,
            "manual_weights": combo.manual_weights,
            "is_default": combo.is_default,
            "enabled": combo.enabled,
            "source": combo.source,
            **(combo.family_rerank.metadata() if combo.family_rerank else {}),
        }
        for combo in combos
    ]


def build_ensemble_command_plan(
    *,
    ctx: WorkspaceContext,
    args: argparse.Namespace,
    train_records: dict,
    model_config: dict,
    ensemble_config: dict,
    combos: tuple[ResolvedCombo, ...],
    validation_result: WorkspaceValidationResult | None = None,
    run_id: str | None = None,
    cli_args: Sequence[str] = (),
) -> CommandPlan:
    """Build a read-only command plan for ensemble_fusion."""

    plan_run_id = run_id or getattr(args, "run_id", None) or generate_run_id("ensemble_fusion")
    inputs = list(input_refs_from_validation(validation_result)) if validation_result else []
    record_file = getattr(args, "record_file", "latest_train_records.json")
    inputs.append(_record_input_ref(ctx, record_file))

    config_fingerprints = {}
    if validation_result is not None:
        config_fingerprints = {
            artifact.name: artifact.fingerprint
            for artifact in validation_result.artifacts
            if artifact.fingerprint
        }

    combo_warnings = [warning for combo in combos for warning in combo.warnings]
    warnings = tuple(combo_warnings) + _validation_warnings(validation_result)

    metadata = {
        "resolved_combos": _combo_metadata(combos),
        "combo_selection_policy": "include-disabled" if getattr(args, "include_disabled_combos", False) else "enabled-only",
        "strict_membership": True,
        "expected_anchor": train_records.get("anchor_date"),
        "lineage_validation": "deferred-to-execution",
        "record_file": record_file,
        "freq": getattr(args, "freq", None) or model_config.get("freq", "week"),
        "no_backtest": bool(getattr(args, "no_backtest", False)),
        "no_charts": bool(getattr(args, "no_charts", False)),
        "detailed_analysis": bool(getattr(args, "detailed_analysis", False)),
        "save_csv": bool(getattr(args, "save_csv", False)),
        "date_filter": {
            "start_date": getattr(args, "start_date", None),
            "end_date": getattr(args, "end_date", None),
            "only_last_years": getattr(args, "only_last_years", 0),
            "only_last_months": getattr(args, "only_last_months", 0),
        },
        "combo_count": len(combos),
        "model_count": len({model for combo in combos for model in combo.models}),
        "ensemble_config_present": bool(ensemble_config),
        "anchor_date": train_records.get("anchor_date"),
        "experiment_name": train_records.get("experiment_name"),
    }

    return CommandPlan(
        command="ensemble_fusion",
        workspace=ctx.root.as_posix(),
        run_id=plan_run_id,
        mode=_mode_from_args(args),
        args=tuple(cli_args),
        inputs=_dedupe_inputs(inputs),
        outputs=_plan_outputs(args, plan_run_id),
        states=_plan_states(args),
        steps=_plan_steps(args),
        config_fingerprints=config_fingerprints,
        warnings=warnings,
        metadata=metadata,
    )

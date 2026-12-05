import json
import os
import subprocess
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from quantpits.config_contracts.validators import validate_ensemble_config
from quantpits.ensemble.analytics import calculate_family_loo
from quantpits.ensemble.execution import EnsembleExecutionError
from quantpits.ensemble.pipeline import run_single_combo_pipeline
from quantpits.ensemble.service import prepare_ensemble_run
from quantpits.ensemble.transforms import family_rerank, rank_family_members
from quantpits.ensemble.types import EnsembleRunConfig, EnsembleRunOptions
from quantpits.utils.ensemble_plan import EnsemblePlanError, resolve_ensemble_combos
from quantpits.utils.ensemble_utils import FAMILY_RERANK, parse_family_rerank
from quantpits.utils.workspace import WorkspaceContext
from tests.quantpits.ensemble.test_pipeline import _args, _hooks, _request


ANCHOR = "2024-11-27"
GROUPS = {"first": ["x", "y"], "second": ["z"]}


def _scores():
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp(ANCHOR)], list("EDCBA")], names=["datetime", "instrument"]
    )
    return pd.DataFrame(
        {"x": [None, None, 1, 2, 4], "y": [None, None, 3, None, 1], "z": [None, 1, None, 2, 3]},
        index=index,
    )


def _config(**overrides):
    return {"method": FAMILY_RERANK, "groups": GROUPS, "default": True, **overrides}


def test_import_is_workspace_independent(tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(Path(__file__).resolve().parents[3]))
    env.pop("QLIB_WORKSPACE_DIR", None)
    env.pop("MLFLOW_TRACKING_URI", None)
    subprocess.run(
        [sys.executable, "-c", "import sys; from quantpits.ensemble.transforms import family_rerank;"
         " assert not ({'qlib', 'mlflow', 'quantpits.utils.env'} & sys.modules.keys())"],
        cwd=tmp_path, env=env, check=True, timeout=30,
    )
    assert not list(tmp_path.iterdir())


def test_family_rerank_retains_missing_scores_through_both_rank_stages():
    scores = _scores()
    result = family_rerank(scores, GROUPS)
    assert result.droplevel("datetime").to_dict() == pytest.approx(
        {"A": 1, "B": 7 / 12, "C": 0.5, "D": 5 / 12}
    )
    assert result.index.is_monotonic_increasing
    assert "E" not in result.index.get_level_values("instrument")
    weighted = family_rerank(scores, GROUPS, {"first": 3, "second": 1})
    assert weighted.loc[(pd.Timestamp(ANCHOR), "D")] == pytest.approx(11 / 24)
    zero_weight = family_rerank(scores, GROUPS, {"first": 1, "second": 0})
    assert list(zero_weight.droplevel("datetime").index) == ["A", "B", "C"]


def test_average_rank_ties_and_singleton_follow_percentile_convention():
    scores = _scores().fillna(2).loc[:, ["x", "y", "z"]]
    scores.loc[:, :] = 2
    assert family_rerank(scores, GROUPS).tolist() == [0.6] * 5
    assert family_rerank(scores.iloc[:1], GROUPS).tolist() == [1.0]


@pytest.mark.parametrize(
    "override",
    [
        {"groups": None}, {"groups": {"only": ["x", "y", "z"]}},
        {"groups": {"a": ["x", "x"], "b": ["z"]}}, {"groups": {"a": ["x"], "b": ["x"]}},
        {"groups": {"a": ["x"], "b": []}}, {"group_weights": None},
        {"group_weights": {"first": 1}}, {"group_weights": {"first": -1, "second": 2}},
        {"group_weights": {"first": 0, "second": 0}}, {"group_weights": {"first": True, "second": 1}},
        {"group_weights": {"first": float("nan"), "second": 1}},
        {"group_weights": {"first": float("inf"), "second": 1}},
        {"models": ["x", "y"]}, {"method": "equal", "models": ["x", "y", "z"]},
    ],
)
def test_group_schema_is_shared_by_validation_and_execution_planning(override):
    config = {"combos": {"family": {**_config(), **override}}}
    assert any(msg.code == "invalid-family-rerank" for msg in validate_ensemble_config(config))
    with pytest.raises(EnsemblePlanError):
        resolve_ensemble_combos(args=Namespace(combo="family"), train_records={}, ensemble_config=config)


@pytest.mark.parametrize("selector", ["combo", "from_config", "from_config_all"])
def test_plan_uses_canonical_members_in_group_order(selector):
    config = {"combos": {"family": _config(models=["z@static", "x@static", "y"])}}
    records = {"models": {f"{model}@static": model for model in "xyz"}}
    args = Namespace(**{selector: "family" if selector == "combo" else True})
    combo, = resolve_ensemble_combos(args=args, train_records=records, ensemble_config=config)
    assert combo.models == ("x@static", "y@static", "z@static")
    assert combo.family_rerank.groups == (("first", ("x@static", "y@static")), ("second", ("z@static",)))
    assert validate_ensemble_config(config) == []


def test_aliases_cannot_duplicate_or_replace_a_resolved_member():
    config = {"combos": {"family": dict(_config(), groups={"first": ["x", "y"], "second": ["x@static"]})}}
    records = {"models": {f"{model}@static": model for model in "xyzw"}}
    args = Namespace(combo="family")
    with pytest.raises(EnsemblePlanError, match="duplicate resolved model"):
        resolve_ensemble_combos(args=args, train_records=records, ensemble_config=config)
    config["combos"]["family"] = _config(models=["x", "y", "w"])
    with pytest.raises(EnsemblePlanError, match="models must match"):
        resolve_ensemble_combos(args=args, train_records=records, ensemble_config=config)


def test_prepare_checks_normalization_and_the_cycle_fingerprint(tmp_path):
    records = {"models": {f"{model}@static": model for model in "xyz"}}
    config = EnsembleRunConfig(records, {}, {"combos": {"family": _config()}})
    context = WorkspaceContext.from_root(tmp_path)

    def prepare(**kwargs):
        return prepare_ensemble_run(
            ctx=context, options=EnsembleRunOptions(combo="family", **kwargs),
            cli_args=(), run_config=config, validate=False,
        )

    with pytest.raises(EnsemblePlanError, match="requires --norm-method rank"):
        prepare(norm_method="zscore")
    with pytest.raises(EnsemblePlanError, match="changed since cycle capture"):
        prepare(expected_family_rerank="none")
    fingerprint = prepare().combos[0].family_rerank.fingerprint
    assert prepare(expected_family_rerank=fingerprint).combos[0].family_rerank.fingerprint == fingerprint


def test_family_loo_uses_reranked_scores_and_reports_undefined_members():
    scores = _scores()
    spec = parse_family_rerank(_config())
    final = family_rerank(scores, GROUPS)
    contrib, unavailable = calculate_family_loo(rank_family_members(scores), final, spec)
    assert unavailable == {}
    reduced = family_rerank(scores, {"first": ["y"], "second": ["z"]})
    assert contrib["x"]["loo_ic"] == round(final.corr(reduced), 6)
    singleton_group_removed = rank_family_members(scores)[["x", "y"]].mean(axis=1).rank(pct=True).dropna()
    assert contrib["z"]["loo_ic"] == round(final.corr(singleton_group_removed), 6)
    one_active_group = parse_family_rerank({"method": FAMILY_RERANK, "groups": {"on": ["x"], "off": ["y"]},
                                          "group_weights": {"on": 1, "off": 0}})
    final = family_rerank(scores, {"on": ["x"], "off": ["y"]}, {"on": 1, "off": 0})
    contrib, unavailable = calculate_family_loo(rank_family_members(scores), final, one_active_group)
    assert unavailable == {"x": "no_positive_weight_group"}
    assert contrib["y"]["delta"] == 0.0


def test_family_loo_reports_constant_scores_without_nan():
    spec = parse_family_rerank(_config())
    scores = _scores().fillna(1)
    scores.loc[:, :] = 1
    final = family_rerank(scores, GROUPS)
    contributions, unavailable = calculate_family_loo(rank_family_members(scores), final, spec)
    assert contributions == {}
    assert unavailable == dict.fromkeys(spec.models, "undefined_correlation")


@pytest.mark.parametrize(
    "missing_models, message",
    [("xyz", "has no score at anchor"), ("x", "missing member scores at anchor .*: x")],
)
def test_anchor_without_scores_fails_before_persistence(missing_models, message):
    frame = _scores()
    family = parse_family_rerank(_config())
    raw = frame.assign(**dict.fromkeys(missing_models, float("nan")))
    request = _request(method=FAMILY_RERANK, selected_models=family.models, loaded_models=family.models,
                       norm_df=raw.fillna(0.5), family_rerank=family, raw_df=raw,
                       anchor_date=ANCHOR)
    calls = []
    with pytest.raises(EnsembleExecutionError, match=message):
        run_single_combo_pipeline(request, hooks=_hooks(calls))
    assert calls == []


def test_family_pipeline_writes_honest_snapshot_and_ledger(tmp_path, monkeypatch):
    from quantpits.ensemble import persistence
    from quantpits.ensemble.pipeline import default_single_combo_pipeline_hooks
    from quantpits.utils import predict_utils

    frame = _scores()
    family = parse_family_rerank(_config())
    saved = {}

    def save(**kwargs):
        saved.update(kwargs)
        return "record-1"

    def inspect(record_id, *, expected_tags, **kwargs):
        assert record_id == "record-1"
        assert expected_tags["family_rerank_fingerprint"] == family.fingerprint
        return {"recorder_id": record_id, "contained": True}

    monkeypatch.setattr(predict_utils, "save_predictions_to_recorder", save)
    monkeypatch.setattr(persistence, "inspect_saved_recorder", inspect)
    sample = _hooks()
    hooks = replace(
        default_single_combo_pipeline_hooks(),
        run_backtest=sample.run_backtest, risk_analysis_and_leaderboard=sample.risk_analysis_and_leaderboard,
    )
    request = _request(method=FAMILY_RERANK, selected_models=family.models, loaded_models=family.models,
                       norm_df=frame.fillna(0.5), family_rerank=family, raw_df=frame, anchor_date=ANCHOR,
                       args=_args(output_dir=str(tmp_path / "output"), no_charts=True, workspace_root=str(tmp_path)))
    outcome = run_single_combo_pipeline(request, hooks=hooks)
    assert outcome.to_legacy_dict()["groups"] == GROUPS
    pd.testing.assert_series_equal(saved["pred"]["score"], family_rerank(frame, GROUPS))
    record = json.loads((tmp_path / "config/ensemble_records.json").read_text())["combo_meta"]["combo_a"]
    snapshot = json.loads(next((tmp_path / "output").glob("ensemble_fusion_config*.json")).read_text())
    ledger = json.loads((tmp_path / "data/fusion_run_ledger.jsonl").read_text())
    loo = json.loads(next((tmp_path / "output").glob("model_contribution*.json")).read_text())
    for metadata in (record, snapshot, ledger):
        assert metadata["groups"] == GROUPS
        assert metadata["group_order"] == list(GROUPS)
        assert metadata["group_weights"] == {"first": 0.5, "second": 0.5}
        assert "static_weights" not in metadata
    assert loo["method"] == ledger["loo_method"] == "family_rerank_loo_corr"
    assert loo["models"] == list(family.models)

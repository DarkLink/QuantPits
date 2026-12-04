import pandas as pd
import pytest

from quantpits.order.command import OrderRunConfig
from quantpits.order.opinions import ModelOpinionsRequest, build_model_opinions
from quantpits.training.records import ModelRecordEntry, TrainingRecordSnapshot


def _config():
    return OrderRunConfig(
        merged_config={}, cashflow_config={}, strategy_config={},
        ensemble_config={"combos": {"demo": {"models": ["m1"], "default": True}}},
        ensemble_records={"combos": {"demo": "combo-rid"}},
        train_records={"models": {"m1": "model-rid"}, "experiment_name": "Train"},
    )


def test_opinions_use_config_snapshot_and_report_optional_source_failure():
    sorted_frame = pd.DataFrame({"score": [0.9, 0.8]}, index=["A", "B"])
    calls = []

    def load(record_id, experiment):
        calls.append((record_id, experiment))
        if record_id == "model-rid":
            raise RuntimeError("unavailable")
        return sorted_frame

    result = build_model_opinions(ModelOpinionsRequest(
        focus_instruments=("A", "B"), current_holding_instruments=("B",),
        top_k=2, drop_n=1, buy_suggestion_factor=2,
        sorted_predictions=sorted_frame, trade_date="2026-01-02",
        run_config=_config(), load_prediction=load,
    ))
    assert result is not None
    assert calls == [("combo-rid", "Ensemble_Fusion"), ("model-rid", "Train")]
    assert result.dataframe.loc["A", "order_basis"].startswith("BUY")
    assert result.warnings and "model_m1" in result.warnings[0]


def test_all_optional_failures_remain_visible_with_order_basis():
    sorted_frame = pd.DataFrame({"score": [0.9]}, index=["A"])

    def fail(record_id, experiment):
        raise RuntimeError(f"unavailable: {record_id}")

    result = build_model_opinions(ModelOpinionsRequest(
        focus_instruments=("A",), current_holding_instruments=(),
        top_k=1, drop_n=1, buy_suggestion_factor=2,
        sorted_predictions=sorted_frame, trade_date="2026-01-02",
        run_config=_config(), load_prediction=fail,
    ))
    assert result is not None
    assert result.dataframe.columns.tolist() == ["order_basis"]
    assert len(result.warnings) == 2


def _family_config(*, cycle=False):
    groups = {"a-trees": ["gbm@static"], "z-sequence": ["gru@static"]}
    sources = {"gru@static": "fixed-gru", "gbm@static": "fixed-gbm"}
    saved = {
        "method": "family_rerank",
        "groups": groups,
        "group_order": ["z-sequence", "a-trees"],
        "group_weights": {"z-sequence": 0.5, "a-trees": 0.5},
    }
    records = {"combos": {"Family": "combo-rid"}, "combo_meta": {"Family": saved}}
    config = {"combos": {"Family": {"method": "family_rerank", "groups": groups}}}
    training = {"models": sources.copy(), "experiment_name": "Train"}
    if cycle:
        saved["recorder_id"] = "combo-rid"
        records["source_recorders"] = sources
        config = {}  # The order workspace can consume a cycle from a different producer.
        training = TrainingRecordSnapshot(tuple(
            ModelRecordEntry(
                model, model.split("@")[0], "static", "train", "ready", recorder, "FixedExperiment",
                requested_anchor="2026-01-02", prediction_start="2026-01-02",
                prediction_end="2026-01-02", prediction_rows=2,
            )
            for model, recorder in sources.items()
        )).to_dict()
    else:
        saved.update(record_id="combo-rid", models=list(sources), source_recorders=sources)
    return OrderRunConfig({}, {}, {}, config, records, training)


def _family_opinions(config):
    sorted_frame = pd.DataFrame({"score": [0.9, 0.8]}, index=["A", "B"])
    calls = []

    def load(record_id, experiment):
        calls.append((record_id, experiment))
        return sorted_frame

    result = build_model_opinions(ModelOpinionsRequest(
        focus_instruments=("A", "B"), current_holding_instruments=(),
        top_k=2, drop_n=1, buy_suggestion_factor=2,
        sorted_predictions=sorted_frame, trade_date="2026-01-05",
        run_config=config, load_prediction=load,
    ))
    return result, calls


@pytest.mark.parametrize("cycle", [False, True])
def test_family_opinions_follow_saved_group_order_and_member_recorders(cycle):
    result, calls = _family_opinions(_family_config(cycle=cycle))
    experiment = "FixedExperiment" if cycle else "Train"
    assert calls == [("combo-rid", "Ensemble_Fusion"), ("fixed-gbm", experiment), ("fixed-gru", experiment)]
    assert result.combo_composition == {"Family": ["gru@static", "gbm@static"]}
    assert result.dataframe.columns.tolist() == ["order_basis", "combo_Family", "model_gbm@static", "model_gru@static"]
    assert result.warnings == ()


@pytest.mark.parametrize("missing_source", [False, True])
def test_family_opinions_report_unavailable_members_and_keep_matching_sources(missing_source):
    config = _family_config()
    if missing_source:
        del config.ensemble_records["combo_meta"]["Family"]["source_recorders"]["gru@static"]
    else:
        config.train_records["models"]["gru@static"] = "later-gru"
    result, calls = _family_opinions(config)
    assert calls == [("combo-rid", "Ensemble_Fusion"), ("fixed-gbm", "Train")]
    assert result.combo_composition == {"Family": ["gru@static", "gbm@static"]}
    assert "model_gru@static" not in result.dataframe
    assert len(result.warnings) == 1 and "model_gru@static" in result.warnings[0]


@pytest.mark.parametrize("invalid", ["record_id", "group_order", "models"])
def test_invalid_saved_family_membership_is_visible_and_preserves_legacy_opinions(invalid):
    config = _family_config()
    combos = config.ensemble_config["combos"]
    combos["Family"]["models"] = ["gru@static", "gbm@static"]
    combos["Legacy"] = {"models": ["other@static"]}
    config.ensemble_records["combos"]["Legacy"] = "legacy-combo"
    config.train_records["models"]["other@static"] = "other-rid"
    saved = config.ensemble_records["combo_meta"]["Family"]
    saved[invalid] = {
        "record_id": "older-combo",
        "group_order": ["z-sequence", "z-sequence"],
        "models": ["gru@static", "other@static"],
    }[invalid]
    result, calls = _family_opinions(config)
    assert calls == [("combo-rid", "Ensemble_Fusion"), ("legacy-combo", "Ensemble_Fusion"), ("other-rid", "Train")]
    assert result.combo_composition == {"Family": [], "Legacy": ["other@static"]}
    assert len(result.warnings) == 1 and "combo_Family" in result.warnings[0]

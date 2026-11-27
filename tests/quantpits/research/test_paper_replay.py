"""The in-memory trajectory agrees with the native paper account workflow."""

from copy import deepcopy
from dataclasses import replace

import pandas as pd
import pytest

from quantpits.research import paper_replay, paper_workflow
from quantpits.research.paper_accounting import PaperError
from quantpits.research.paper_market import PaperMarket
from quantpits.research.paper_planning import validate_plan, validate_replay_plan
from quantpits.research.paper_replay import PaperReplayCycle, replay_paper
from quantpits.research.paper_store import PaperStore
from quantpits.utils.config_loader import load_workspace_config
from tests.quantpits.research.test_paper_weekly import (
    BUY, DATES, HELD, RULES, calendar, debit_workspace, event, feature, make_workspace, write_json,
)


GENERATED_AT = "2024-04-19T08:00:00Z"


def _cycles(signal, pairs=((0, 1), (2, 3))):
    scores = pd.read_pickle(signal)["score"]
    return [PaperReplayCycle(
        cycle_id=f"week-{number}", anchor=DATES[anchor], trade_date=DATES[trade],
        signal_id=f"fixed-signal-{number}", scores=scores.xs(pd.Timestamp(DATES[anchor]), level="datetime").to_dict(),
        market_rules=dict(RULES, date=DATES[trade]),
    ) for number, (anchor, trade) in enumerate(pairs, 1)]


def _replay(workflow, initial, cycles, **kwargs):
    options = {"provider_root": workflow.ctx.qlib_data_dir, "market": "custom_pool",
               "strategy": load_workspace_config(workflow.ctx.root)["strategy"],
               "execution": workflow.config["execution"], "through": DATES[-1],
               "generated_at": GENERATED_AT}
    return replay_paper(initial, cycles, **dict(options, **kwargs))


def _bytes(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("opening_debit", [False, True])
def test_two_period_replay_matches_paper_journal(tmp_path, monkeypatch, opening_debit):
    workspace = debit_workspace if opening_debit else make_workspace
    workflow, source, provider, signal = workspace(tmp_path)
    calendar(provider, len(DATES))
    feature(provider, BUY[0], "open", [10, 11, 10, 10, 10])  # First primary is blocked at its limit.
    scores = pd.read_pickle(signal)
    second = scores.index.get_level_values("datetime") == pd.Timestamp(DATES[2])
    scores.loc[second, "score"] = scores.loc[second, "score"].to_numpy()[::-1]
    scores.to_pickle(signal)
    cycles = _cycles(signal)
    monkeypatch.setattr(paper_workflow, "now", lambda: GENERATED_AT)
    bootstrap = workflow.bootstrap(source, DATES[0])["bootstrap"]
    events = [event("return-funding", "EXTERNAL", "-20", DATES[4]),
              event("funding", "EXTERNAL", "20", DATES[1]),
              event("distribution", "DIVIDEND", "1.20", DATES[2])]
    for notice in events:
        workflow.add_event(notice)
    expected_plans, expected_settlements = [], []
    for cycle, closes in zip(cycles, (DATES[1:3], DATES[3:])):
        expected_plans.append(workflow.plan(cycle.cycle_id, cycle.anchor, cycle.trade_date,
                                            rules=cycle.market_rules)["plan"])
        expected_settlements.append(workflow.settle(cycle.cycle_id)["settlement"])
        for selected in closes:
            workflow.value(selected)
    journal = workflow.store.read()
    expected_valuations = [bootstrap["valuation"], *(row["result"] for row in journal["valuations"])]
    before = _bytes(tmp_path)

    def unexpected_store(*args, **kwargs):
        pytest.fail("replay attempted to use a paper journal")

    with monkeypatch.context() as patch:
        for method in ("read", "write", "locked"):
            patch.setattr(PaperStore, method, unexpected_store)
        result = _replay(workflow, bootstrap["state"], cycles, events=events,
                         allow_initial_negative_cash=opening_debit)

    assert result["status"] == "COMPLETE"
    assert _bytes(tmp_path) == before
    assert [row["status"] for row in result["cycles"]] == ["SETTLED", "SETTLED"]
    for row, plan, settlement in zip(result["cycles"], expected_plans, expected_settlements):
        assert dict(row["plan"], source=plan["source"]) == plan
        assert dict(row["settlement"], plan_digest=settlement["plan_digest"]) == settlement
        assert any(decision["status"] == "FILLED" for decision in settlement["decisions"])
    assert result["cycles"][1]["plan"]["prior"]["positions"] == result["cycles"][0]["settlement"]["after"]["positions"]
    assert result["final_state"] == journal["records"][-1]["result"]["after"]
    assert [row["result"] for row in result["valuations"]] == expected_valuations
    assert expected_valuations[-1]["unit_nav"] is None  # Funding netted to zero but was observed.

    research_plan = result["cycles"][0]["plan"]
    with pytest.raises(PaperError, match="frozen signal source identity"):
        validate_plan(research_plan, allow_negative_cash=opening_debit)
    changed = deepcopy(research_plan)
    changed["scores"][BUY[0]] += 1
    with pytest.raises(PaperError, match="scores differ"):
        validate_replay_plan(changed, allow_negative_cash=opening_debit)
    if opening_debit:
        with pytest.raises(PaperError, match="nonnegative"):
            _replay(workflow, bootstrap["state"], cycles)


@pytest.mark.parametrize("all_suspended", [False, True])
def test_missing_open_surface_waits_unless_all_requested_names_are_explicitly_suspended(tmp_path, all_suspended):
    workflow, source, provider, signal = make_workspace(tmp_path)
    calendar(provider, len(DATES))
    for instrument in BUY + HELD:
        feature(provider, instrument, "open", [10, 10, 10, float("nan"), 10])
    initial = workflow.bootstrap(source, DATES[0])["bootstrap"]["state"]
    cycles = _cycles(signal, pairs=((0, 1), (2, 3), (3, 4)))
    suspended = {category: dict(rule, suspended=True) for category, rule in RULES["boards"].items()}
    rules = dict(cycles[1].market_rules, boards=suspended, instruments={} if all_suspended else {BUY[0]: {"suspended": False}})
    cycles[1] = replace(cycles[1], market_rules=rules)
    result = _replay(workflow, initial, cycles)
    middle = result["cycles"][1]
    assert [row["cycle_id"] for row in result["cycles"]] == [cycle.cycle_id for cycle in cycles]
    assert BUY[0] in {p["instrument"] for p in middle["plan"]["prior"]["positions"]}
    if all_suspended:
        assert result["status"] == "COMPLETE"
        assert middle["settlement"]["total_fees"] == "0.00"
        assert any(decision["reason"] == "SUSPENDED" for decision in middle["settlement"]["decisions"])
        assert all(decision["status"] == "SKIPPED" for decision in middle["settlement"]["decisions"])
    else:
        assert result["status"] == "WAITING_FOR_DATA"
        assert result["stop"] == {"stage": "SETTLEMENT", "date": DATES[3],
                                  "reason": "EXECUTION_OPEN_SURFACE_MISSING", "cycle_id": cycles[1].cycle_id}
        assert [row["status"] for row in result["cycles"]] == ["SETTLED", "WAITING_FOR_DATA", "BLOCKED_PREDECESSOR"]
        assert middle["settlement"] is None
        assert result["final_state"] == result["cycles"][0]["settlement"]["after"]
        assert [row["result"]["date"] for row in result["valuations"]] == DATES[:3]


def test_missing_close_keeps_daily_quality_and_never_uses_a_future_observation(tmp_path):
    workflow, source, provider, signal = make_workspace(tmp_path, topk=1)
    calendar(provider, len(DATES))
    write_json(source, {"current_date": DATES[0], "current_cash": 2100, "current_holding": []})
    feature(provider, BUY[0], "close", [10, float("nan"), 11, float("nan"), 12])
    initial = workflow.bootstrap(source, DATES[0])["bootstrap"]["state"]
    result = _replay(workflow, initial, _cycles(signal, pairs=((0, 1),)))
    values = [row["result"] for row in result["valuations"]]
    assert result["status"] == "PARTIAL"
    assert [row["status"] for row in values] == ["COMPLETE", "PARTIAL", "COMPLETE", "STALE", "COMPLETE"]
    assert values[1]["nav"] is None
    assert values[3]["nav"] == values[2]["nav"]
    assert values[3]["positions"][0]["price_date"] == DATES[2]


def test_future_calendar_cannot_supply_execution_and_dates_do_not_roll(tmp_path):
    workflow, source, provider, signal = make_workspace(tmp_path)
    cycles = _cycles(signal)
    initial = workflow.bootstrap(source, DATES[0])["bootstrap"]["state"]
    result = _replay(workflow, initial, cycles)
    assert result["status"] == "WAITING_FOR_DATA"
    assert result["cycles"][0]["plan"]["calendar_status"] == "VERIFIED"  # Only in the future calendar.
    assert result["stop"]["date"] == DATES[1]
    assert result["final_state"] == initial
    calendar(provider, len(DATES))
    bad_date = replace(cycles[0], trade_date=DATES[2], market_rules=dict(RULES, date=DATES[2]))
    with pytest.raises(PaperError, match="next actual trading session"):
        _replay(workflow, initial, [bad_date, cycles[1]])


def test_bad_execution_coverage_preserves_the_settled_prefix(tmp_path, monkeypatch):
    workflow, source, provider, signal = make_workspace(tmp_path)
    calendar(provider, len(DATES))
    initial = workflow.bootstrap(source, DATES[0])["bootstrap"]["state"]
    real_quotes = PaperMarket.execution_quotes

    def incomplete(self, selected, instruments):
        result = real_quotes(self, selected, instruments)
        if selected == DATES[3]:
            result.pop(instruments[0])
        return result

    monkeypatch.setattr(PaperMarket, "execution_quotes", incomplete)
    cycles = _cycles(signal, pairs=((0, 1), (2, 3), (3, 4)))
    result = _replay(workflow, initial, cycles)
    assert [row["status"] for row in result["cycles"]] == ["SETTLED", "FAILED", "BLOCKED_PREDECESSOR"]
    assert result["status"] == "FAILED"
    assert "exact request" in result["stop"]["detail"]
    assert result["final_state"] == result["cycles"][0]["settlement"]["after"]


def test_control_interrupt_propagates_without_any_account_write(tmp_path, monkeypatch):
    workflow, source, provider, signal = make_workspace(tmp_path)
    calendar(provider, len(DATES))
    initial = workflow.bootstrap(source, DATES[0])["bootstrap"]["state"]
    before = _bytes(tmp_path)
    real_settle = paper_replay.settle_plan

    def interrupt(plan, *args, **kwargs):
        if plan["trade_date"] == DATES[3]:
            raise KeyboardInterrupt
        return real_settle(plan, *args, **kwargs)

    monkeypatch.setattr(paper_replay, "settle_plan", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _replay(workflow, initial, _cycles(signal))
    assert _bytes(tmp_path) == before

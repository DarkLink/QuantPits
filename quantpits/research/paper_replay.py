"""Continuous paper accounting from explicit historical inputs, with no journal."""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Mapping, Optional

from quantpits.evidence.contracts import finite_number
from quantpits.portfolio.market import HistoricalCycleInputError
from quantpits.portfolio.signals import ReplayInputError
from quantpits.research.paper_accounting import (
    ZERO, PaperError, amount, apply_events, cash_context, date, decimal, execution_config,
    opening_valuation, remember_buy_locks, remember_closes, settle_plan, state, token,
    validate_event, validate_rules, valuation,
)
from quantpits.research.paper_market import PaperMarket, observe_execution, verify_closes
from quantpits.research.paper_planning import make_plan, strategy_config, validate_plan_time, validate_replay_plan
from quantpits.utils.workspace import fingerprint_value


@dataclass(frozen=True)
class PaperReplayCycle:
    """A fixed score cross-section and dated execution rules for one anchor."""

    cycle_id: str
    anchor: str
    trade_date: str
    signal_id: str
    scores: Mapping[str, Optional[float]]
    market_rules: dict


def _prepare_cycles(cycles, start, through):
    prepared = []
    ids = set()
    predecessor = start
    for cycle in cycles:
        if not isinstance(cycle, PaperReplayCycle):
            raise PaperError("replay cycles must be PaperReplayCycle inputs")
        cycle_id = token(cycle.cycle_id)
        token(cycle.signal_id)
        if cycle_id in ids or not predecessor <= date(cycle.anchor) < date(cycle.trade_date) <= through:
            raise PaperError("replay cycles require unique IDs and ordered, non-overlapping dates")
        if not isinstance(cycle.scores, Mapping) or any(not isinstance(i, str) or not i for i in cycle.scores):
            raise PaperError("replay scores require instrument keys")
        scores = {i: float(value) if finite_number(value) else None for i, value in cycle.scores.items()}
        validate_rules(cycle.market_rules, cycle.trade_date)
        prepared.append(replace(cycle, scores=scores, market_rules=deepcopy(cycle.market_rules)))
        ids.add(cycle_id)
        predecessor = cycle.trade_date
    if not prepared:
        raise PaperError("replay requires at least one cycle")
    return prepared


def _ordered_events(events, start, through):
    ordered = []
    ids = set()
    for event in events:
        if not isinstance(event, dict):
            raise PaperError("replay events must be paper event objects")
        validate_event(event)
        if event["event_id"] in ids or event["effective_date"] <= start or event["booking_date"] > through:
            raise PaperError("replay events require unique IDs and dates within the replay")
        ordered.append(deepcopy(event))
        ids.add(event["event_id"])
    return sorted(ordered, key=lambda event: (event["booking_date"], event["event_id"]))


def _check_schedule(market, cycles, start, through):
    market.check_date(start, actual=True)
    market.check_date(through, actual=True)
    for cycle in cycles:
        market.check_date(cycle.anchor, actual=True)
        market.check_date(cycle.trade_date, actual=True)
        following = bisect_right(market.calendar, cycle.anchor)
        if following < len(market.calendar) and market.calendar[following] != cycle.trade_date:
            raise PaperError("replay execution must use the next actual trading session")


def _observed_closes(market, selected, instruments):
    previous_count = len(market.receipts)
    closes = market.closes(selected, instruments)
    receipts = market.receipts[previous_count:]
    verify_closes(receipts, selected, closes)
    return closes, receipts


@cash_context
def replay_paper(initial_state, cycles, *, provider_root, market, strategy, execution, through,
                 generated_at, events=(), allow_initial_negative_cash=False):
    """Replay fixed weekly signals and mark every actual session through `through`.

    The caller supplies a stable provider, timezone-aware plan time and score
    cross-sections from its research inputs. Dates, rules and source identifiers
    are fixed for the run. Results are derived data and contain no journal state.
    """
    initial = state(initial_state, allow_negative_cash=allow_initial_negative_cash)
    allow_debit = initial.cash < ZERO
    start = initial.as_of_date
    through = date(through)
    token(market)
    validate_plan_time(generated_at)
    strategy = strategy_config(strategy)
    execution = execution_config(execution)
    cycles = _prepare_cycles(cycles, start, through)
    events = _ordered_events(events, start, through)
    booking_dates = [event["booking_date"] for event in events]
    prices = PaperMarket(provider_root)
    _check_schedule(prices, cycles, start, through)

    current = initial.to_dict()
    rows = [{"cycle_id": cycle.cycle_id, "anchor": cycle.anchor, "trade_date": cycle.trade_date,
             "signal_id": cycle.signal_id, "scores_sha256": fingerprint_value(cycle.scores),
             "status": "BLOCKED_PREDECESSOR", "plan": None, "settlement": None}
            for cycle in cycles]
    result = {"initial_state": current, "through": through, "market": market, "provider_root": str(prices.root),
              "cycles": rows, "valuations": []}
    cashflow, has_external = ZERO, False
    record_count, event_index = 0, 0
    day_index = bisect_right(prices.calendar, start)
    cached, locks = {}, {}
    stage, selected, active_row = "BOOTSTRAP", start, None

    def finish(status, reason=None, detail=None):
        if reason is None:
            result["stop"] = None
        else:
            result["stop"] = {"stage": stage, "date": selected, "reason": reason}
            if active_row is not None:
                active_row["status"] = status
                result["stop"]["cycle_id"] = active_row["cycle_id"]
            if detail is not None:
                result["stop"]["detail"] = detail
        result.update(status=status, final_state=current)
        return result

    def due(day):
        return events[event_index:bisect_right(booking_dates, day, lo=event_index)]

    def advance(after, booked, external):
        nonlocal current, cashflow, has_external, record_count, event_index
        current = after
        cashflow += decimal(external)
        has_external |= any(event["kind"] == "EXTERNAL" for event in booked)
        record_count += 1
        event_index += len(booked)

    def save_valuation(valued, closes, receipts):
        result["valuations"].append({"result": valued, "observed_closes": closes,
                                     "price_receipts": receipts, "record_count": record_count})
        remember_closes(cached, valued)

    def value_through(end):
        nonlocal day_index, stage, selected
        stage = "VALUATION"
        while day_index < len(prices.calendar) and prices.calendar[day_index] <= end:
            selected = prices.calendar[day_index]
            booked = due(selected)
            after, external = current, "0.00"
            if booked:
                after, external = apply_events(current, booked, allow_negative_cash=allow_debit)
            closes, receipts = _observed_closes(prices, selected, [p["instrument"] for p in after["positions"]])
            valued = valuation(
                after, selected, closes, cached, baseline_nav, amount(cashflow + decimal(external)),
                has_external or any(event["kind"] == "EXTERNAL" for event in booked),
                allow_negative_cash=allow_debit,
            )
            if booked:
                advance(after, booked, external)
            save_valuation(valued, closes, receipts)
            day_index += 1

    try:
        if prices.check_date(start, actual=True) != "VERIFIED":
            return finish("WAITING_FOR_DATA", "ACTUAL_CALENDAR_MISSING")
        closes, receipts = _observed_closes(prices, start, [p.instrument for p in initial.positions])
        if any(value is None for value in closes.values()):
            return finish("WAITING_FOR_DATA", "INITIAL_CLOSES_MISSING")
        baseline = opening_valuation(current, start, closes, allow_negative_cash=allow_debit)
        baseline_nav = baseline["nav"]
        save_valuation(baseline, closes, receipts)

        for cycle, row in zip(cycles, rows):
            value_through(cycle.anchor)
            stage, selected, active_row = "PLAN", cycle.anchor, row
            if prices.check_date(selected, actual=True) != "VERIFIED":
                return finish("WAITING_FOR_DATA", "ACTUAL_CALENDAR_MISSING")
            universe, universe_source = prices.universe(market, selected)
            held = {position["instrument"] for position in current["positions"]}
            closes, receipts = _observed_closes(prices, selected, set(universe) | held)
            source = {"kind": "REPLAY_SCORES", "anchor": selected, "signal_id": cycle.signal_id,
                      "scores_sha256": row["scores_sha256"], "universe_source": universe_source,
                      "provider_root": str(prices.root), "price_receipts": receipts}
            plan = make_plan(
                account_id=initial.portfolio_id, cycle_id=cycle.cycle_id, anchor=selected,
                trade_date=cycle.trade_date, generated_at=generated_at, prior=current, market=market,
                universe=universe, scores=cycle.scores, closes=closes, strategy=strategy,
                execution=execution, source=source, market_rules=cycle.market_rules,
                calendar_status=prices.check_date(cycle.trade_date), predecessor_record_count=record_count,
                allow_negative_cash=allow_debit,
            )
            validate_replay_plan(plan, allow_negative_cash=allow_debit)
            row["plan"] = plan

            stage, selected = "SETTLEMENT", cycle.trade_date
            observed = observe_execution(prices, plan)
            if observed["status"] == "WAITING_FOR_DATA":
                return finish("WAITING_FOR_DATA", observed.get("reason", "ACTUAL_CALENDAR_MISSING"))
            booked = due(selected)
            settlement = settle_plan(plan, current, observed["quotes"], observed["rules"], booked, locks.copy(),
                                     allow_negative_cash=allow_debit)
            advance(settlement["after"], booked, settlement["external_cashflow"])
            remember_buy_locks(locks, settlement)
            row.update(status="SETTLED", settlement=settlement)
            active_row = None

        value_through(through)
        selected = through
        if prices.check_date(through, actual=True) != "VERIFIED":
            return finish("WAITING_FOR_DATA", "ACTUAL_CALENDAR_MISSING")
    except (ValueError, OSError, HistoricalCycleInputError, ReplayInputError) as exc:
        return finish("FAILED", type(exc).__name__, str(exc))

    quality = {item["result"]["status"] for item in result["valuations"]}
    if "PARTIAL" in quality:
        return finish("PARTIAL")
    return finish("STALE" if "STALE" in quality else "COMPLETE")

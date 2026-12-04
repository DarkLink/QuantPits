from dataclasses import FrozenInstanceError
from decimal import Decimal

import pytest

from quantpits.portfolio import PortfolioState, Position
from quantpits.portfolio.state import ShadowAccountingContractError


def position(instrument="SH600001", quantity=100, book_cost="800"):
    return {"instrument": instrument, "quantity": quantity, "book_cost": book_cost}


def state_payload(cash="1000", positions=(), as_of_date="2026-01-02"):
    return {
        "portfolio_id": "portfolio-synthetic",
        "as_of_date": as_of_date,
        "cash": cash,
        "positions": list(positions),
    }


def test_portfolio_state_canonicalizes_opening_debit_and_freezes_positions():
    state = PortfolioState.from_dict(state_payload("-123.4500", (position(book_cost="800.00"),)))
    assert state.cash == Decimal("-123.45")
    assert state.to_dict() == {
        **state_payload("-123.45", (position(),)),
        "digest": state.digest,
    }
    assert isinstance(state.positions, tuple)
    with pytest.raises(FrozenInstanceError):
        state.positions[0].quantity = 200


@pytest.mark.parametrize(
    "value", [None, "", " ", True, 1, 1.0, "abc", "NaN", "Infinity", "-Infinity", " 1"]
)
def test_cash_requires_a_finite_decimal_string(value):
    with pytest.raises(ShadowAccountingContractError):
        PortfolioState.from_dict(state_payload(cash=value))


@pytest.mark.parametrize("value", [None, "", " ", True, 100.0, 0, -1])
def test_position_quantity_requires_a_positive_integer(value):
    with pytest.raises(ShadowAccountingContractError):
        PortfolioState.from_dict(state_payload(positions=(position(quantity=value),)))


@pytest.mark.parametrize("value", ["sh600001", "SH60001", "US000001", " SH600001"])
def test_position_instrument_requires_a_canonical_identity(value):
    with pytest.raises(ShadowAccountingContractError):
        PortfolioState.from_dict(state_payload(positions=(position(instrument=value),)))


@pytest.mark.parametrize("value", ["2026-1-02", "2026-02-30", " 2026-01-02", None])
def test_state_requires_a_canonical_calendar_date(value):
    with pytest.raises(ShadowAccountingContractError):
        PortfolioState.from_dict(state_payload(as_of_date=value))


@pytest.mark.parametrize("instruments", [("SZ000002", "SH600001"), ("SH600001", "SH600001")])
def test_positions_must_be_unique_and_sorted(instruments):
    with pytest.raises(ShadowAccountingContractError, match="unique and sorted"):
        PortfolioState.from_dict(state_payload(positions=tuple(position(code) for code in instruments)))


def test_state_digest_is_computed_by_the_state():
    with pytest.raises(ShadowAccountingContractError, match="fields mismatch"):
        PortfolioState.from_dict({**state_payload(), "digest": "0" * 64})


@pytest.mark.parametrize("constructor", [PortfolioState, Position])
def test_state_and_position_require_validated_construction(constructor):
    with pytest.raises(ShadowAccountingContractError):
        constructor()

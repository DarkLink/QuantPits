"""Strict position and portfolio state representations and their digests."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


class ShadowAccountingContractError(ValueError):
    """Raised when a caller-provided accounting contract is invalid."""


_INSTRUMENT_RE = re.compile(r"^(?:SH|SZ)[0-9]{6}$")
_ZERO = Decimal("0")


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ShadowAccountingContractError("%s must be an object" % field)
    return value


def _require_keys(value: Mapping[str, Any], expected: Sequence[str], field: str) -> None:
    actual = set(value)
    required = set(expected)
    if actual != required:
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        raise ShadowAccountingContractError(
            "%s fields mismatch (missing=%r, extra=%r)" % (field, missing, extra)
        )


def _strict_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ShadowAccountingContractError("%s must be a non-empty exact string" % field)
    return value


def _strict_decimal(
    value: Any,
    field: str,
    *,
    minimum: Optional[Decimal] = None,
    maximum_exclusive: Optional[Decimal] = None,
) -> Decimal:
    raw = _strict_string(value, field)
    try:
        result = Decimal(raw)
    except InvalidOperation as exc:
        raise ShadowAccountingContractError("%s must be a decimal string" % field) from exc
    if not result.is_finite():
        raise ShadowAccountingContractError("%s must be finite" % field)
    if minimum is not None and result < minimum:
        raise ShadowAccountingContractError("%s is below its minimum" % field)
    if maximum_exclusive is not None and result >= maximum_exclusive:
        raise ShadowAccountingContractError("%s is above its exclusive maximum" % field)
    return result


def _strict_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ShadowAccountingContractError("%s must be a positive integer" % field)
    return value


def _strict_date(value: Any, field: str) -> str:
    raw = _strict_string(value, field)
    try:
        parsed = datetime.strptime(raw, "%Y-%m-%d")
    except ValueError as exc:
        raise ShadowAccountingContractError("%s must be YYYY-MM-DD" % field) from exc
    if parsed.strftime("%Y-%m-%d") != raw:
        raise ShadowAccountingContractError("%s must be YYYY-MM-DD" % field)
    return raw


def _instrument(value: Any, field: str) -> str:
    raw = _strict_string(value, field)
    if _INSTRUMENT_RE.fullmatch(raw) is None:
        raise ShadowAccountingContractError("%s must be a canonical SH/SZ instrument" % field)
    return raw


def _decimal_text(value: Decimal) -> str:
    if value == _ZERO:
        return "0"
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _new_frozen(cls: Any, **values: Any) -> Any:
    obj = object.__new__(cls)
    for field, value in values.items():
        object.__setattr__(obj, field, value)
    return obj


@dataclass(frozen=True, init=False)
class ShadowPosition:
    instrument: str
    quantity: int
    book_cost: Decimal

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise ShadowAccountingContractError("positions require strict aggregate construction")

    @classmethod
    def _from_mapping(cls, value: Any, field: str) -> "ShadowPosition":
        row = _require_mapping(value, field)
        _require_keys(row, ("instrument", "quantity", "book_cost"), field)
        return _new_frozen(
            cls,
            instrument=_instrument(row["instrument"], field + ".instrument"),
            quantity=_strict_positive_int(row["quantity"], field + ".quantity"),
            book_cost=_strict_decimal(row["book_cost"], field + ".book_cost", minimum=_ZERO),
        )

    def _raw(self) -> Dict[str, Any]:
        return {
            "instrument": self.instrument,
            "quantity": self.quantity,
            "book_cost": _decimal_text(self.book_cost),
        }


@dataclass(frozen=True, init=False)
class ShadowPortfolioState:
    portfolio_id: str
    as_of_date: str
    cash: Decimal
    positions: Tuple[ShadowPosition, ...]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise ShadowAccountingContractError("states require from_dict")

    @classmethod
    def from_dict(cls, value: Any) -> "ShadowPortfolioState":
        raw = _require_mapping(value, "state")
        _require_keys(raw, ("portfolio_id", "as_of_date", "cash", "positions"), "state")
        rows = raw["positions"]
        if not isinstance(rows, (list, tuple)):
            raise ShadowAccountingContractError("state.positions must be a list")
        positions = tuple(
            ShadowPosition._from_mapping(row, "state.positions[%d]" % index)
            for index, row in enumerate(rows)
        )
        identities = tuple(item.instrument for item in positions)
        if identities != tuple(sorted(identities)) or len(set(identities)) != len(identities):
            raise ShadowAccountingContractError("state.positions must be unique and sorted")
        return _new_frozen(
            cls,
            portfolio_id=_strict_string(raw["portfolio_id"], "state.portfolio_id"),
            as_of_date=_strict_date(raw["as_of_date"], "state.as_of_date"),
            cash=_strict_decimal(raw["cash"], "state.cash"),
            positions=positions,
        )

    def _payload(self) -> Dict[str, Any]:
        return {
            "portfolio_id": self.portfolio_id,
            "as_of_date": self.as_of_date,
            "cash": _decimal_text(self.cash),
            "positions": [item._raw() for item in self.positions],
        }

    @property
    def digest(self) -> str:
        return _digest(self._payload())

    def to_dict(self) -> Dict[str, Any]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload

    def _validated_copy(self) -> "ShadowPortfolioState":
        return self.from_dict(self._payload())


# Preserve the historical class names for callers and serialized references.
Position = ShadowPosition
PortfolioState = ShadowPortfolioState

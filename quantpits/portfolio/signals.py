"""Decode saved prediction rows and date-specific instrument membership."""

from __future__ import annotations

import io
from datetime import datetime
from types import MappingProxyType
from typing import Any, Mapping, Sequence, Tuple


class ReplayContractError(ValueError):
    """A caller-supplied replay representation is invalid."""


class ReplayInputError(RuntimeError):
    """A sealed or provider input cannot be observed exactly."""

    def __init__(self, message: str, evidence: Sequence[Mapping[str, Any]] = ()) -> None:
        super().__init__(message)
        self.evidence = tuple(MappingProxyType(dict(item)) for item in evidence)


def _strict_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ReplayContractError("%s must be non-empty canonical text" % name)
    return value


def _strict_date(value: Any, name: str) -> str:
    value = _strict_text(value, name)
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ReplayContractError("%s must be YYYY-MM-DD" % name) from exc
    if parsed.strftime("%Y-%m-%d") != value:
        raise ReplayContractError("%s must be a canonical date" % name)
    return value


def prediction_frame(data: bytes, model_name: str) -> Mapping[str, Tuple[Tuple[str, Any], ...]]:
    """Decode a trusted prediction pickle into ordered session rows."""
    import pandas as pd

    try:
        value = pd.read_pickle(io.BytesIO(data))
    except (KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except Exception as exc:
        raise ReplayInputError("prediction safe decode failed: %s" % type(exc).__name__) from exc
    if isinstance(value, pd.Series):
        value = value.to_frame("score")
    if not isinstance(value, pd.DataFrame) or value.empty:
        raise ReplayInputError("prediction must be a non-empty frame")
    if list(value.columns) == ["score"]:
        result = value.copy()
    elif len(value.columns) > 1 and list(value.columns).count("score") == 1:
        result = value[["score"]].copy()
    else:
        raise ReplayInputError("prediction must contain one unique score column")
    if not isinstance(result.index, pd.MultiIndex) or set(result.index.names) != {
        "datetime", "instrument",
    } or len(result.index.names) != 2:
        raise ReplayInputError("prediction index must be exact datetime/instrument MultiIndex")
    if result.index.has_duplicates:
        raise ReplayInputError("prediction contains duplicate datetime/instrument rows")
    dates = pd.to_datetime(result.index.get_level_values("datetime"), errors="raise")
    if getattr(dates, "tz", None) is not None or any(item != item.normalize() for item in dates):
        raise ReplayInputError("prediction dates must be timezone-naive midnight sessions")
    instruments = result.index.get_level_values("instrument")
    if any(not isinstance(item, str) or not item or item.strip() != item for item in instruments):
        raise ReplayInputError("prediction instruments must be canonical text")
    result.index = pd.MultiIndex.from_arrays(
        [dates, instruments], names=["datetime", "instrument"],
    )
    result.columns = [model_name]
    result = result.sort_index()
    by_date = {}
    for date, group in result.groupby(level="datetime", sort=True):
        selected = group.droplevel("datetime")
        by_date[pd.Timestamp(date).strftime("%Y-%m-%d")] = tuple(
            (instrument, value) for instrument, value in selected[model_name].items()
        )
    return MappingProxyType(by_date)


def universe_intervals(data: bytes) -> Tuple[Tuple[str, str, str], ...]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReplayInputError("universe is not UTF-8") from exc
    rows = []
    for raw in text.splitlines():
        fields = raw.strip().replace(",", "\t").split()
        if not fields:
            continue
        if len(fields) != 3:
            raise ReplayInputError("universe row must contain instrument/start/end")
        instrument = _strict_text(fields[0], "universe instrument")
        start = _strict_date(fields[1], "universe start")
        end = _strict_date(fields[2], "universe end")
        if start > end:
            raise ReplayInputError("universe interval is inverted")
        rows.append((instrument, start, end))
    if not rows:
        raise ReplayInputError("universe inventory is empty")
    return tuple(rows)


def universe_at(intervals: Sequence[Tuple[str, str, str]], anchor: str) -> Tuple[str, ...]:
    members = [instrument for instrument, start, end in intervals if start <= anchor <= end]
    if not members or len(members) != len(set(members)):
        raise ReplayInputError("eligible universe is empty or has overlapping identities")
    return tuple(members)

"""Read stable Qlib calendar and cash-price evidence from local provider files."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import struct
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


DERIVATION_RULE = "IEEE754_FLOAT64_DIVISION_THEN_17G_V1"
_CASH_PRICE_AUTHORITY = object()
_INSTRUMENT_PREFIXES = ("SH", "SZ")


class HistoricalCycleContractError(ValueError):
    """A caller representation violates the B2 contract."""


class HistoricalCycleInputError(RuntimeError):
    """A private or provider input could not be observed exactly."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest_bytes(data: bytes, domain: str = "raw_bytes") -> Dict[str, Any]:
    return {
        "algorithm": "sha256", "domain": domain,
        "value": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
    }


def digest_payload(value: Any) -> Dict[str, Any]:
    """Hash the canonical JSON bytes used by cash-price receipts."""
    return _digest_bytes(_canonical_json(value), "canonical_json")


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise HistoricalCycleContractError("%s must be non-empty exact text" % field)
    return value


def _date(value: Any, field: str) -> str:
    raw = _text(value, field)
    try:
        from datetime import datetime
        parsed = datetime.strptime(raw, "%Y-%m-%d")
    except ValueError as exc:
        raise HistoricalCycleContractError("%s must be YYYY-MM-DD" % field) from exc
    if parsed.strftime("%Y-%m-%d") != raw:
        raise HistoricalCycleContractError("%s must be YYYY-MM-DD" % field)
    return raw


def _instrument(value: Any, field: str) -> str:
    raw = _text(value, field)
    if len(raw) != 8 or raw[:2] not in _INSTRUMENT_PREFIXES or not raw[2:].isdigit():
        raise HistoricalCycleContractError("%s must be a canonical SH/SZ instrument" % field)
    return raw


def _strict_decimal(value: Any, field: str, *, positive: bool = False) -> Decimal:
    raw = _text(value, field)
    try:
        result = Decimal(raw)
    except InvalidOperation as exc:
        raise HistoricalCycleContractError("%s must be a decimal string" % field) from exc
    if not result.is_finite() or (positive and result <= 0):
        raise HistoricalCycleContractError("%s must be finite%s" % (field, " and positive" if positive else ""))
    return result


def _path_identity(info: os.stat_result) -> Tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _root_identity(root: Path) -> Tuple[int, int, int, int, int]:
    info = os.lstat(str(root))
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise HistoricalCycleInputError("authority root must be a physical directory")
    # Directory size/mtime necessarily change when a child is created.  The
    # namespace continuity fact is the physical directory object itself.
    return (info.st_dev, info.st_ino, info.st_mode, 0, 0)


def _physical_file(root: Path, logical: str) -> Path:
    if not isinstance(logical, str) or not logical or "\\" in logical or "\0" in logical:
        raise HistoricalCycleInputError("source logical path is invalid")
    relative = Path(logical)
    if relative.is_absolute() or relative.as_posix() != logical or any(
        part in ("", ".", "..") for part in relative.parts
    ):
        raise HistoricalCycleInputError("source logical path is not canonical")
    canonical_root = root.resolve(strict=True)
    current = canonical_root
    for index, part in enumerate(relative.parts):
        current = current / part
        try:
            info = os.lstat(str(current))
        except FileNotFoundError:
            return current
        if stat.S_ISLNK(info.st_mode):
            raise HistoricalCycleInputError("source path contains a symlink alias")
        if index < len(relative.parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise HistoricalCycleInputError("source path contains a non-directory ancestor")
    try:
        current.resolve(strict=False).relative_to(canonical_root)
    except ValueError as exc:
        raise HistoricalCycleInputError("source path escapes its authority root") from exc
    return current


def stable_read(root: Path, logical: str, *, allow_missing: bool = False) -> Optional[bytes]:
    """Read an exclusive file within a physical root and check its identity."""
    root_before = _root_identity(root)
    path = _physical_file(root, logical)
    try:
        before = os.lstat(str(path))
    except FileNotFoundError:
        if allow_missing and _root_identity(root) == root_before:
            return None
        raise HistoricalCycleInputError("source file is missing: %s" % logical)
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode) or before.st_nlink != 1:
        raise HistoricalCycleInputError("source is not an exclusive regular file: %s" % logical)
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        data = handle.read()
        opened_after = os.fstat(handle.fileno())
    after = os.lstat(str(path))
    identities = tuple(_path_identity(item) for item in (before, opened, opened_after, after))
    if len(set(identities)) != 1 or _root_identity(root) != root_before:
        raise HistoricalCycleInputError("source identity changed during read: %s" % logical)
    return data


@dataclass(frozen=True, init=False)
class CashPriceReceipt:
    observation_kind: str
    observation_date: str
    calendar_position: int
    requested_instruments: Tuple[str, ...]
    rows: Tuple[Mapping[str, Any], ...]
    observed_instruments: Tuple[str, ...]
    missing_instruments: Tuple[str, ...]
    invalid_instruments: Tuple[str, ...]
    digest: Mapping[str, Any]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.pop("_authority", None) is not _CASH_PRICE_AUTHORITY or args:
            raise HistoricalCycleContractError("cash-price receipts are observer-owned")
        for key, value in kwargs.items():
            object.__setattr__(self, key, value)

    def _payload(self) -> Dict[str, Any]:
        return {
            "observation_kind": self.observation_kind,
            "observation_date": self.observation_date,
            "calendar_position": self.calendar_position,
            "requested_instruments": list(self.requested_instruments),
            "rows": [dict(item) for item in self.rows],
            "observed_instruments": list(self.observed_instruments),
            "missing_instruments": list(self.missing_instruments),
            "invalid_instruments": list(self.invalid_instruments),
            "counts": {
                "requested": len(self.requested_instruments),
                "raw_sources": len(self.rows) * 2,
                "observed": len(self.observed_instruments),
                "missing": len(self.missing_instruments),
                "invalid": len(self.invalid_instruments),
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        result = self._payload()
        result["digest"] = dict(self.digest)
        return result

    def _validated_copy(self) -> "CashPriceReceipt":
        if self.observation_kind not in ("CASH_CLOSE", "NEXT_OPEN"):
            raise HistoricalCycleContractError("cash-price receipt kind is invalid")
        _date(self.observation_date, "price receipt date")
        if isinstance(self.calendar_position, bool) or not isinstance(self.calendar_position, int) or self.calendar_position < 0:
            raise HistoricalCycleContractError("cash-price calendar position is invalid")
        if self.requested_instruments != tuple(sorted(set(self.requested_instruments))) or not self.requested_instruments:
            raise HistoricalCycleContractError("cash-price requested set is invalid")
        if tuple(row.get("instrument") for row in self.rows) != self.requested_instruments:
            raise HistoricalCycleContractError("cash-price rows do not exactly cover the requested set")
        for row in self.rows:
            if set(row) != {
                "instrument", "observation_date", "calendar_position", "derived_field",
                "status", "reason_code", "numerator", "denominator", "derivation_rule", "cash_price",
            }:
                raise HistoricalCycleContractError("cash-price row fields are not exact")
            if (
                row["observation_date"] != self.observation_date
                or row["calendar_position"] != self.calendar_position
                or row["derived_field"] != self.observation_kind
                or row["derivation_rule"] != DERIVATION_RULE
                or row["status"] not in ("OBSERVED", "MISSING", "INVALID")
            ):
                raise HistoricalCycleContractError("cash-price row authority fields are inconsistent")
            if (row["status"] == "OBSERVED") != (isinstance(row["cash_price"], str)):
                raise HistoricalCycleContractError("cash-price status/value fields are inconsistent")
            if row["status"] == "OBSERVED":
                _strict_decimal(row["cash_price"], "cash price", positive=True)
        observed = tuple(row["instrument"] for row in self.rows if row["status"] == "OBSERVED")
        missing = tuple(row["instrument"] for row in self.rows if row["status"] == "MISSING")
        invalid = tuple(row["instrument"] for row in self.rows if row["status"] == "INVALID")
        if (observed, missing, invalid) != (
            self.observed_instruments, self.missing_instruments, self.invalid_instruments,
        ):
            raise HistoricalCycleContractError("cash-price partitions are inconsistent")
        expected = digest_payload(self._payload())
        if dict(self.digest) != expected:
            raise HistoricalCycleContractError("cash-price receipt digest is inconsistent")
        return self


class QlibCashPriceObserver:
    """Direct, stable reader for Qlib float32 price/factor words."""

    def __init__(
        self, provider_root: Path, calendar_dates: Sequence[str],
        calendar_digest: Optional[Mapping[str, Any]] = None,
    ) -> None:
        supplied_root = Path(provider_root)
        resolved_root = supplied_root.resolve(strict=True)
        if not supplied_root.is_absolute() or supplied_root != resolved_root:
            raise HistoricalCycleInputError("provider root must be an absolute physical path without aliases")
        self._root = resolved_root
        self._root_identity = _root_identity(self._root)
        dates = tuple(_date(item, "calendar_dates") for item in calendar_dates)
        if not dates or dates != tuple(sorted(set(dates))):
            raise HistoricalCycleContractError("calendar_dates must be non-empty, unique and increasing")
        calendar = stable_read(self._root, "calendars/day.txt")
        assert calendar is not None
        if calendar_digest is not None and _digest_bytes(calendar) != dict(calendar_digest):
            raise HistoricalCycleInputError("provider calendar bytes differ from Stage A")
        try:
            observed_dates = tuple(row.strip()[:10] for row in calendar.decode("utf-8").splitlines() if row.strip())
        except UnicodeDecodeError as exc:
            raise HistoricalCycleInputError("provider calendar is not UTF-8") from exc
        if observed_dates != dates:
            raise HistoricalCycleInputError("provider calendar inventory differs from Stage A")
        self._dates = dates
        self._calendar_digest = _digest_bytes(calendar)
        self._calendar_identity = _path_identity(os.lstat(str(self._root / "calendars/day.txt")))
        self._source_identities: Dict[str, Optional[Tuple[int, int, int, int, int]]] = {}

    def _word(self, instrument: str, field: str, position: int) -> Mapping[str, Any]:
        logical = "features/%s/%s.day.bin" % (instrument.lower(), field)
        path = _physical_file(self._root, logical)
        try:
            current_identity: Optional[Tuple[int, int, int, int, int]] = _path_identity(os.lstat(str(path)))
        except FileNotFoundError:
            current_identity = None
        if logical in self._source_identities and self._source_identities[logical] != current_identity:
            raise HistoricalCycleInputError("price source identity changed within logical replay: %s" % logical)
        self._source_identities.setdefault(logical, current_identity)
        data = stable_read(self._root, logical, allow_missing=True)
        if data is None:
            return {"field": field, "logical_path": logical, "status": "MISSING", "reason_code": "SOURCE_FILE_MISSING", "raw_file_digest": None, "feature_float32_bits": None, "feature_text": None}
        base = {"field": field, "logical_path": logical, "raw_file_digest": _digest_bytes(data)}
        if len(data) < 8 or len(data) % 4:
            return {**base, "status": "INVALID", "reason_code": "MALFORMED_BIN", "feature_float32_bits": None, "feature_text": None}
        start = struct.unpack_from("<f", data, 0)[0]
        if not math.isfinite(start) or int(start) != start:
            return {**base, "status": "INVALID", "reason_code": "INVALID_START_POSITION", "feature_float32_bits": data[:4].hex(), "feature_text": format(float(start), ".17g")}
        offset = (position - int(start) + 1) * 4
        if offset < 4:
            return {**base, "status": "MISSING", "reason_code": "POSITION_BEFORE_START", "feature_float32_bits": None, "feature_text": None}
        if offset + 4 > len(data):
            return {**base, "status": "MISSING", "reason_code": "MISSING_TAIL", "feature_float32_bits": None, "feature_text": None}
        word = data[offset:offset + 4]
        value = struct.unpack("<f", word)[0]
        if not math.isfinite(value):
            return {**base, "status": "INVALID", "reason_code": "NONFINITE_WORD", "feature_float32_bits": word.hex(), "feature_text": format(float(value), ".17g")}
        return {**base, "status": "OBSERVED", "reason_code": "OBSERVED", "feature_float32_bits": word.hex(), "feature_text": format(float(value), ".17g")}

    def _observe(self, kind: str, date: str, requested: Sequence[str]) -> CashPriceReceipt:
        if _root_identity(self._root) != self._root_identity:
            raise HistoricalCycleInputError("provider root identity changed")
        calendar = stable_read(self._root, "calendars/day.txt")
        assert calendar is not None
        if (
            _digest_bytes(calendar) != self._calendar_digest
            or _path_identity(os.lstat(str(self._root / "calendars/day.txt"))) != self._calendar_identity
        ):
            raise HistoricalCycleInputError("provider calendar identity changed")
        date = _date(date, "observation_date")
        if date not in self._dates:
            raise HistoricalCycleContractError("observation date is absent from calendar")
        instruments = tuple(_instrument(item, "requested_instruments") for item in requested)
        if not instruments or instruments != tuple(sorted(set(instruments))):
            raise HistoricalCycleContractError("requested instruments must be non-empty, unique and sorted")
        position = self._dates.index(date)
        field = "close" if kind == "CASH_CLOSE" else "open"
        rows = []
        for instrument in instruments:
            numerator = self._word(instrument, field, position)
            denominator = self._word(instrument, "factor", position)
            status = "OBSERVED"
            reason = "OBSERVED"
            cash = None
            if numerator["status"] == "MISSING" or denominator["status"] == "MISSING":
                status, reason = "MISSING", "NUMERATOR_OR_FACTOR_MISSING"
            elif numerator["status"] != "OBSERVED" or denominator["status"] != "OBSERVED":
                status, reason = "INVALID", "NUMERATOR_OR_FACTOR_INVALID"
            else:
                factor = float(denominator["feature_text"])
                value = float(numerator["feature_text"])
                derived = value / factor if factor > 0 else float("nan")
                if factor <= 0 or not math.isfinite(derived) or derived <= 0:
                    status, reason = "INVALID", "INVALID_FACTOR_OR_DERIVED_PRICE"
                else:
                    cash = format(derived, ".17g")
            rows.append(MappingProxyType({
                "instrument": instrument, "observation_date": date,
                "calendar_position": position, "derived_field": kind,
                "status": status, "reason_code": reason,
                "numerator": numerator, "denominator": denominator,
                "derivation_rule": DERIVATION_RULE, "cash_price": cash,
            }))
        observed = tuple(row["instrument"] for row in rows if row["status"] == "OBSERVED")
        missing = tuple(row["instrument"] for row in rows if row["status"] == "MISSING")
        invalid = tuple(row["instrument"] for row in rows if row["status"] == "INVALID")
        payload = {
            "observation_kind": kind, "observation_date": date, "calendar_position": position,
            "requested_instruments": list(instruments), "rows": [dict(row) for row in rows],
            "observed_instruments": list(observed), "missing_instruments": list(missing),
            "invalid_instruments": list(invalid),
            "counts": {
                "requested": len(instruments), "raw_sources": len(rows) * 2,
                "observed": len(observed), "missing": len(missing), "invalid": len(invalid),
            },
        }
        if _root_identity(self._root) != self._root_identity:
            raise HistoricalCycleInputError("provider root identity changed")
        return CashPriceReceipt(
            _authority=_CASH_PRICE_AUTHORITY, observation_kind=kind, observation_date=date,
            calendar_position=position, requested_instruments=instruments, rows=tuple(rows),
            observed_instruments=observed, missing_instruments=missing, invalid_instruments=invalid,
            digest=MappingProxyType(digest_payload(payload)),
        )

    def observe_anchor_close(self, *, anchor_date: str, requested_instruments: Sequence[str]) -> CashPriceReceipt:
        return self._observe("CASH_CLOSE", anchor_date, requested_instruments)

    def observe_next_open(self, *, trade_date: str, requested_instruments: Sequence[str]) -> CashPriceReceipt:
        return self._observe("NEXT_OPEN", trade_date, requested_instruments)

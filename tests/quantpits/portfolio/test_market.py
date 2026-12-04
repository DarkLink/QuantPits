import os
import struct
from dataclasses import replace

import pytest

from quantpits.portfolio import CashPriceReceipt, QlibCashPriceObserver
from quantpits.portfolio.market import HistoricalCycleContractError, HistoricalCycleInputError


DATES = ("2024-04-05", "2024-04-08")
INSTRUMENTS = ("SH600001", "SZ000002")


def feature_words(*words):
    return struct.pack("<%sf" % len(words), *words)


@pytest.fixture
def provider(tmp_path):
    root = tmp_path / "provider"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars/day.txt").write_text("\n".join(DATES) + "\n")
    for instrument in INSTRUMENTS:
        features = root / "features" / instrument.lower()
        features.mkdir(parents=True)
        (features / "close.day.bin").write_bytes(feature_words(0, 18, 20))
        (features / "open.day.bin").write_bytes(feature_words(0, 22, 24))
        (features / "factor.day.bin").write_bytes(feature_words(0, 2, 2))
    return root


def test_cash_price_observer_derives_distinct_close_and_open_receipts(provider):
    observer = QlibCashPriceObserver(provider, DATES)
    close = observer.observe_anchor_close(anchor_date=DATES[0], requested_instruments=INSTRUMENTS)
    opened = observer.observe_next_open(trade_date=DATES[1], requested_instruments=INSTRUMENTS)
    for receipt, kind, field, cash in (
        (close, "CASH_CLOSE", "close", "9"),
        (opened, "NEXT_OPEN", "open", "12"),
    ):
        assert isinstance(receipt, CashPriceReceipt)
        assert receipt.observation_kind == kind
        assert receipt.observed_instruments == INSTRUMENTS
        assert [row["cash_price"] for row in receipt.rows] == [cash, cash]
        assert all(row["numerator"]["field"] == field for row in receipt.rows)
        assert all(row["denominator"]["field"] == "factor" for row in receipt.rows)
        with pytest.raises(HistoricalCycleContractError, match="observer-owned"):
            replace(receipt)


@pytest.mark.parametrize(
    "field,data,position,status,reason",
    [
        ("factor", None, 0, "MISSING", "NUMERATOR_OR_FACTOR_MISSING"),
        ("close", None, 0, "MISSING", "NUMERATOR_OR_FACTOR_MISSING"),
        ("factor", feature_words(0, 0, 2), 0, "INVALID", "INVALID_FACTOR_OR_DERIVED_PRICE"),
        ("factor", feature_words(0, -1, 2), 0, "INVALID", "INVALID_FACTOR_OR_DERIVED_PRICE"),
        ("open", b"bad", 1, "INVALID", "NUMERATOR_OR_FACTOR_INVALID"),
        ("close", feature_words(0, float("nan"), 20), 0, "INVALID", "NUMERATOR_OR_FACTOR_INVALID"),
        ("close", feature_words(1, 20), 0, "MISSING", "NUMERATOR_OR_FACTOR_MISSING"),
        ("close", feature_words(0, 18), 1, "MISSING", "NUMERATOR_OR_FACTOR_MISSING"),
    ],
)
def test_cash_price_receipt_keeps_missing_and_invalid_members(provider, field, data, position, status, reason):
    path = provider / "features/sh600001" / (field + ".day.bin")
    if data is None:
        path.unlink()
    else:
        path.write_bytes(data)
    observer = QlibCashPriceObserver(provider, DATES)
    if field == "open":
        receipt = observer.observe_next_open(trade_date=DATES[position], requested_instruments=INSTRUMENTS)
    else:
        receipt = observer.observe_anchor_close(anchor_date=DATES[position], requested_instruments=INSTRUMENTS)
    row, other = receipt.rows
    assert (row["instrument"], row["status"], row["reason_code"]) == (INSTRUMENTS[0], status, reason)
    assert (other["instrument"], other["status"]) == (INSTRUMENTS[1], "OBSERVED")


@pytest.mark.parametrize("requested", [(), ("SH600001", "SH600001")])
def test_cash_prices_require_a_nonempty_unique_request(provider, requested):
    observer = QlibCashPriceObserver(provider, DATES)
    with pytest.raises(HistoricalCycleContractError, match="requested instruments"):
        observer.observe_anchor_close(anchor_date=DATES[0], requested_instruments=requested)


def test_cash_prices_require_a_calendar_session(provider):
    observer = QlibCashPriceObserver(provider, DATES)
    with pytest.raises(HistoricalCycleContractError, match="absent from calendar"):
        observer.observe_anchor_close(anchor_date="2024-04-06", requested_instruments=INSTRUMENTS)


def test_observer_requires_a_physical_provider_path(provider):
    alias = provider.parent / "provider-alias"
    alias.symlink_to(provider, target_is_directory=True)
    with pytest.raises(HistoricalCycleInputError, match="provider root"):
        QlibCashPriceObserver(alias, DATES)


@pytest.mark.parametrize("link_kind,reason", [("symlink", "symlink"), ("hardlink", "exclusive")])
def test_observer_rejects_aliased_price_files(provider, link_kind, reason):
    path = provider / "features/sh600001/close.day.bin"
    alternate = path.with_name("alternate.bin")
    if link_kind == "symlink":
        path.rename(alternate)
        path.symlink_to(alternate.name)
    else:
        os.link(path, alternate)
    observer = QlibCashPriceObserver(provider, DATES)
    with pytest.raises(HistoricalCycleInputError, match=reason):
        observer.observe_anchor_close(anchor_date=DATES[0], requested_instruments=INSTRUMENTS)


@pytest.mark.parametrize(
    "source,tail,reason",
    [
        ("features/sh600001/factor.day.bin", feature_words(2), "price source identity changed"),
        ("calendars/day.txt", b"\n", "calendar identity changed"),
    ],
)
def test_cash_price_observation_detects_source_changes(provider, source, tail, reason):
    observer = QlibCashPriceObserver(provider, DATES)
    observer.observe_anchor_close(anchor_date=DATES[0], requested_instruments=INSTRUMENTS)
    path = provider / source
    path.write_bytes(path.read_bytes() + tail)
    with pytest.raises(HistoricalCycleInputError, match=reason):
        observer.observe_next_open(trade_date=DATES[1], requested_instruments=INSTRUMENTS)

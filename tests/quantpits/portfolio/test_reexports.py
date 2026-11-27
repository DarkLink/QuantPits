"""Compatibility and import boundaries for the shared portfolio primitives."""

import os
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from quantpits import portfolio, research
from quantpits.portfolio import market, signals, state
from quantpits.research import accounting, historical_cycle, replay


def test_legacy_names_resolve_to_shared_objects():
    assert accounting.ShadowPosition is portfolio.Position
    assert accounting.ShadowPortfolioState is research.ShadowPortfolioState is portfolio.PortfolioState
    assert accounting.ShadowAccountingContractError is state.ShadowAccountingContractError
    assert replay.ReplayInputError is signals.ReplayInputError
    assert replay.ReplayContractError is signals.ReplayContractError
    assert replay._prediction_frame is portfolio.prediction_frame
    assert replay._universe_at is portfolio.universe_at
    assert replay._universe_intervals is portfolio.universe_intervals
    assert historical_cycle.HistoricalCycleContractError is market.HistoricalCycleContractError
    assert historical_cycle.HistoricalCycleInputError is market.HistoricalCycleInputError
    assert historical_cycle._stable_read is portfolio.stable_read
    assert historical_cycle._digest_payload is portfolio.digest_payload


def test_legacy_observer_preserves_receipt_and_shadow_conversion(tmp_path):
    day = "2024-04-05"
    instrument = "SH600001"
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars" / "day.txt").write_text(day + "\n")
    features = tmp_path / "features" / instrument.lower()
    features.mkdir(parents=True)
    for field, value in (("close", 18), ("factor", 2)):
        (features / (field + ".day.bin")).write_bytes(struct.pack("<ff", 0, value))

    shared = portfolio.QlibCashPriceObserver(tmp_path, (day,)).observe_anchor_close(
        anchor_date=day, requested_instruments=(instrument,),
    )
    legacy = research.QlibCashPriceObserver(tmp_path, (day,)).observe_anchor_close(
        anchor_date=day, requested_instruments=(instrument,),
    )
    assert type(shared) is portfolio.CashPriceReceipt
    assert type(legacy) is research.CashPriceReceipt
    assert legacy.to_dict() == shared.to_dict()
    assert legacy.to_anchor_snapshot().anchor_date == day
    assert not hasattr(shared, "to_anchor_snapshot")
    for receipt in (shared, legacy):
        with pytest.raises(market.HistoricalCycleContractError, match="observer-owned"):
            replace(receipt)


def test_shared_imports_do_not_load_shadow_or_workspace_runtime(tmp_path):
    env = os.environ.copy()
    env.pop("QLIB_WORKSPACE_DIR", None)
    env.pop("MLFLOW_TRACKING_URI", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    code = """
import os
import sys

cwd = os.getcwd()
import quantpits.portfolio
assert 'pandas' not in sys.modules
from quantpits.ensemble import saved_evaluation
from quantpits.operations import native
from quantpits.research import account_comparison_reports, paper_workflow

for name in ('qlib', 'mlflow', 'quantpits.utils.env', 'quantpits.research.accounting',
             'quantpits.research.replay', 'quantpits.research.historical_cycle'):
    assert name not in sys.modules, name
assert os.getcwd() == cwd
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=str(tmp_path), env=env,
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []

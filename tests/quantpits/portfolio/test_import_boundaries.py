"""Import boundaries for the portfolio and research entry points."""

import os
import subprocess
import sys
from pathlib import Path


def test_current_imports_are_workspace_independent_and_retired_modules_are_absent(tmp_path):
    env = os.environ.copy()
    env.pop("QLIB_WORKSPACE_DIR", None)
    env.pop("MLFLOW_TRACKING_URI", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    code = """
import os
import sys
from importlib.util import find_spec

cwd = os.getcwd()
import quantpits.portfolio
assert 'pandas' not in sys.modules
from quantpits.ensemble import saved_evaluation
from quantpits.operations import native
from quantpits.research import account_comparison_reports, paper_replay, paper_workflow
from quantpits.scripts import cycle_evidence

for name in ('qlib', 'mlflow', 'quantpits.utils.env'):
    assert name not in sys.modules, name

for name in (
    'quantpits.research.accounting',
    'quantpits.research.historical_cycle',
    'quantpits.research.historical_window',
    'quantpits.research.historical_window_publication',
    'quantpits.research.intents',
    'quantpits.research.replay',
    'quantpits.scripts.research_replay',
    'quantpits.scripts.research_shadow_cycle',
    'quantpits.scripts.research_shadow_window',
    'quantpits.scripts.research_shadow_window_publish',
):
    assert find_spec(name) is None, name

assert os.getcwd() == cwd
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=str(tmp_path), env=env,
        check=False, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []

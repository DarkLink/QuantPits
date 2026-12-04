import io

import pandas as pd
import pytest

from quantpits.portfolio import prediction_frame
from quantpits.portfolio.signals import ReplayInputError


def test_prediction_frame_rejects_duplicate_session_instrument_rows():
    index = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-04-05"), "SH600001")] * 2,
        names=["datetime", "instrument"],
    )
    stream = io.BytesIO()
    pd.DataFrame({"score": [1.0, 2.0]}, index=index).to_pickle(stream)
    with pytest.raises(ReplayInputError, match="duplicate datetime/instrument"):
        prediction_frame(stream.getvalue(), "model-a")


def test_prediction_decoder_propagates_process_interrupt(monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pd, "read_pickle", interrupt)
    with pytest.raises(KeyboardInterrupt):
        prediction_frame(b"", "model-a")

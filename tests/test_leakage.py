"""Tests guaranteeing strict chronological splits and zero scaling leakage."""

import numpy as np
import pandas as pd
from geofinbert.forecasting.lstm_model import build_chronological_sequences


def test_chronological_no_temporal_or_scaling_leakage():
    dates = pd.date_range("2015-01-01", periods=60, freq="MS")
    # Inject massive spike strictly in test split to verify train-only scaler is unaffected
    f1 = np.arange(60, dtype=float)
    f1[-6:] = 1e6
    df = pd.DataFrame({
        "date": dates,
        "f1": f1,
        "target_ret": np.sin(np.arange(60)),
    })
    bundle = build_chronological_sequences(
        df, ["f1"], "target_ret", seq_len=4,
        train_end="2017-12-01", val_start="2018-01-01", val_end="2018-12-01",
        test_start="2019-01-01", test_end="2019-12-01",
    )
    assert bundle["dates_train"].max() < bundle["dates_val"].min()
    assert bundle["dates_val"].max() < bundle["dates_test"].min()
    # Train scaler mean should come only from first 36 rows (~17.5), NOT skewed by test 1e6 spike
    assert bundle["scaler"].mean_[0] < 30.0

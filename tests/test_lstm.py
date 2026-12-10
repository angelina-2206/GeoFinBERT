"""Tests for LSTM input/output dimensions, Transformer shapes, and checkpoint save/load."""

import tempfile
import numpy as np
import torch
from geofinbert.forecasting.lstm import MultivariateGPRLSTM, TimeSeriesTransformer
from geofinbert.forecasting.training import train_and_evaluate_lstm
from geofinbert.forecasting.prediction import load_and_predict_lstm


def test_lstm_and_transformer_shapes_and_checkpoint_roundtrip():
    rng = np.random.default_rng(1)
    bundle = {
        "X_train": rng.normal(size=(32, 6, 4)).astype(np.float32),
        "y_train": rng.normal(size=(32,)).astype(np.float32),
        "dates_train": np.arange(32),
        "X_val": rng.normal(size=(10, 6, 4)).astype(np.float32),
        "y_val": rng.normal(size=(10,)).astype(np.float32),
        "dates_val": np.arange(10),
        "X_test": rng.normal(size=(8, 6, 4)).astype(np.float32),
        "y_test": rng.normal(size=(8,)).astype(np.float32),
        "dates_test": np.arange(8),
        "feature_names": ["f1", "f2", "f3", "f4"],
        "scaler": None,
    }
    trf = TimeSeriesTransformer(input_dim=4, d_model=16, nhead=2, ensure_positive=True)
    y_trf = trf(torch.from_numpy(bundle["X_test"]))
    assert y_trf.shape == (8,) and (y_trf > 0).all()

    with tempfile.TemporaryDirectory() as tmp:
        res = train_and_evaluate_lstm(
            bundle, "unit_test_lstm", checkpoint_dir=tmp, hidden_dim=8, num_layers=2, max_epochs=3, patience=2
        )
        assert len(res["predictions_df"]) == 8
        reloaded = load_and_predict_lstm(f"{tmp}/unit_test_lstm", bundle["X_test"])
        assert np.allclose(reloaded, res["predictions_df"]["y_pred"].values, atol=1e-5)

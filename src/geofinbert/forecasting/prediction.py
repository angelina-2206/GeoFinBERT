"""Checkpoint loading and inference module for trained GPR-LSTM forecasters."""

import os
import pickle
import numpy as np
import torch

from geofinbert.forecasting.lstm_model import MultivariateGPRLSTM


def load_and_predict_lstm(checkpoint_dir: str, X_seq: np.ndarray) -> np.ndarray:
    """Load saved MultivariateGPRLSTM checkpoint and return predictions on scaled sequence tensor."""
    ckpt_path = os.path.join(checkpoint_dir, "model_best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    model = MultivariateGPRLSTM(
        input_dim=ckpt["input_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        dropout=ckpt["dropout"],
        ensure_positive=ckpt.get("ensure_positive", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_seq.astype(np.float32)).to(device)).cpu().numpy()
    return preds

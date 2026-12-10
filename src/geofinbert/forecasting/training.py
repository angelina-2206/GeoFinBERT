"""Training engine for MultivariateGPRLSTM and TimeSeriesTransformer benchmarks."""

import json
import os
import pickle
import time
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from geofinbert.forecasting.lstm_model import train_and_evaluate_lstm
from geofinbert.forecasting.lstm import TimeSeriesTransformer
from geofinbert.utils import set_seed


def train_and_evaluate_transformer(
    seq_bundle: Dict[str, Any],
    experiment_name: str,
    checkpoint_dir: str = "models/checkpoints/gpr_lstm",
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    batch_size: int = 32,
    max_epochs: int = 80,
    patience: int = 10,
    ensure_positive: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train TimeSeriesTransformer benchmark on exact same chronological splits as GPR-LSTM."""
    set_seed(seed)
    exp_dir = os.path.join(checkpoint_dir, experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    ckpt_path = os.path.join(exp_dir, "transformer_best.pt")

    X_train, y_train = seq_bundle["X_train"], seq_bundle["y_train"]
    X_val, y_val = seq_bundle["X_val"], seq_bundle["y_val"]
    X_test, y_test = seq_bundle["X_test"], seq_bundle["y_test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimeSeriesTransformer(
        input_dim=X_train.shape[-1],
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dropout=dropout,
        ensure_positive=ensure_positive,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    crit = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=min(batch_size, len(X_train)), shuffle=True)
    X_v = torch.from_numpy(X_val).to(device)
    y_v = torch.from_numpy(y_val).to(device)
    X_t = torch.from_numpy(X_test).to(device)

    best_val = float("inf")
    no_imp = 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(crit(model(X_v), y_v).item())
        if vl < best_val:
            best_val = vl
            no_imp = 0
            torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
    model.eval()
    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()

    preds_df = pd.DataFrame({"date": seq_bundle["dates_test"], "y_true": y_test, "y_pred": y_pred, "model": experiment_name})
    return {"predictions_df": preds_df, "best_val_mse": best_val}


__all__ = ["train_and_evaluate_lstm", "train_and_evaluate_transformer"]

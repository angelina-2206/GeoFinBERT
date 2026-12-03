"""
Phase 7 & 8 Multivariate PyTorch GPR-LSTM Forecasting Architecture.

Supports:
- Separate models for Oil and Gold
- Separate tasks for next-period Returns and Realized Volatility
- Strict chronological sequence windowing with zero lookahead leakage
- Scalers & train-only imputation fit strictly on training partition
- Checkpointing, resume support, ReduceLROnPlateau, EarlyStopping, and logging
"""

import json
import os
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from geofinbert.utils import set_seed


class MultivariateGPRLSTM(nn.Module):
    """2-layer PyTorch LSTM forecaster for commodity returns and realized volatility."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        ensure_positive: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.ensure_positive = ensure_positive

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.norm(out[:, -1, :])
        last_hidden = self.dropout(last_hidden)
        pred = self.head(last_hidden).squeeze(-1)
        if self.ensure_positive:
            pred = self.softplus(pred) + 1e-6
        return pred


def build_chronological_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    seq_len: int,
    train_end: str,
    val_start: str,
    val_end: str,
    test_start: str,
    test_end: str,
    date_col: str = "date",
) -> Dict[str, Any]:
    """
    Create strictly chronological train/val/test sequences where each sample at date t
    uses window [t - seq_len + 1 .. t] to predict `target_col` at row t (which is y_{t+1}).

    All missing-value medians and StandardScaler parameters are fit ONLY on training rows.
    Adds binary missingness mask indicators for columns that have missing values in train,
    never backward-filling future data.
    """
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col])
    work = work.sort_values(date_col).reset_index(drop=True)

    # Filter usable feature columns present in df and non-all-NaN in training split
    train_mask_raw = work[date_col] <= pd.Timestamp(train_end)
    usable_feats = [
        c for c in feature_cols
        if c in work.columns and work.loc[train_mask_raw, c].notna().sum() >= 3
    ]
    if not usable_feats:
        raise ValueError(f"No usable non-NaN features in training window for requested {feature_cols}.")

    # Convert +/-inf to NaN strictly before computing training medians
    X_df = work[usable_feats].replace([np.inf, -np.inf], np.nan).copy()
    train_medians = X_df.loc[train_mask_raw, usable_feats].median().fillna(0.0)
    # Add missingness indicator for covariates with gaps (explicitly separating missingness from zero/neutral)
    missing_flag_cols = []
    for c in usable_feats:
        if X_df[c].isna().any():
            mcol = f"{c}__isna"
            X_df[mcol] = X_df[c].isna().astype(float)
            missing_flag_cols.append(mcol)
    X_df[usable_feats] = X_df[usable_feats].fillna(train_medians)

    final_feature_names = list(X_df.columns)
    scaler = StandardScaler()
    scaler.fit(X_df.loc[train_mask_raw, final_feature_names].values)
    X_scaled = scaler.transform(X_df[final_feature_names].values)
    # Clip extreme outlier z-scores safely
    X_scaled = np.clip(X_scaled, -8.0, 8.0)

    y_vals = work[target_col].values.astype(np.float32)
    dates = work[date_col].values

    seq_X, seq_y, seq_dates = [], [], []
    for i in range(seq_len - 1, len(work)):
        if np.isnan(y_vals[i]):
            continue
        seq_X.append(X_scaled[i - seq_len + 1 : i + 1])
        seq_y.append(y_vals[i])
        seq_dates.append(dates[i])

    seq_X = np.asarray(seq_X, dtype=np.float32)
    seq_y = np.asarray(seq_y, dtype=np.float32)
    seq_dates = pd.to_datetime(seq_dates)

    tr_idx = seq_dates <= pd.Timestamp(train_end)
    va_idx = (seq_dates >= pd.Timestamp(val_start)) & (seq_dates <= pd.Timestamp(val_end))
    te_idx = (seq_dates >= pd.Timestamp(test_start)) & (seq_dates <= pd.Timestamp(test_end))

    return {
        "X_train": seq_X[tr_idx],
        "y_train": seq_y[tr_idx],
        "dates_train": seq_dates[tr_idx],
        "X_val": seq_X[va_idx],
        "y_val": seq_y[va_idx],
        "dates_val": seq_dates[va_idx],
        "X_test": seq_X[te_idx],
        "y_test": seq_y[te_idx],
        "dates_test": seq_dates[te_idx],
        "feature_names": final_feature_names,
        "scaler": scaler,
    }


def train_and_evaluate_lstm(
    seq_bundle: Dict[str, Any],
    experiment_name: str,
    checkpoint_dir: str = "models/checkpoints/gpr_lstm",
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    batch_size: int = 32,
    max_epochs: int = 100,
    patience: int = 10,
    ensure_positive: bool = False,
    seed: int = 42,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train MultivariateGPRLSTM with early stopping, LR scheduling, checkpointing, and resume."""
    set_seed(seed)
    exp_dir = os.path.join(checkpoint_dir, experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    ckpt_path = os.path.join(exp_dir, "model_best.pt")

    X_train, y_train = seq_bundle["X_train"], seq_bundle["y_train"]
    X_val, y_val = seq_bundle["X_val"], seq_bundle["y_val"]
    X_test, y_test = seq_bundle["X_test"], seq_bundle["y_test"]

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError(
            f"[{experiment_name}] Empty chronological split: "
            f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train.shape[-1]

    model = MultivariateGPRLSTM(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        ensure_positive=ensure_positive,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    criterion = nn.MSELoss()

    start_epoch = 1
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        start_epoch = ckpt.get("epoch", 0) + 1
        history = ckpt.get("history", [])

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=min(batch_size, len(X_train)),
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    X_test_t = torch.from_numpy(X_test).to(device)

    no_improve = 0
    t0 = time.time()
    for epoch in range(start_epoch, max_epochs + 1):
        model.train()
        tr_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = float(criterion(val_pred, y_val_t).item())

        tr_loss = float(np.mean(tr_losses))
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_mse": tr_loss, "val_mse": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "input_dim": input_dim,
                    "hidden_dim": hidden_dim,
                    "num_layers": num_layers,
                    "dropout": dropout,
                    "ensure_positive": ensure_positive,
                    "feature_names": seq_bundle["feature_names"],
                    "history": history,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    elapsed = time.time() - t0
    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        y_pred_test = model(X_test_t).cpu().numpy()
        y_pred_val = model(X_val_t).cpu().numpy()

    with open(os.path.join(exp_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(seq_bundle["scaler"], f)

    log_info = {
        "experiment_name": experiment_name,
        "device": str(device),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_features": int(input_dim),
        "epochs_run": len(history),
        "best_val_mse": round(best_val_loss, 8),
        "duration_seconds": round(elapsed, 2),
        "history": history,
    }
    with open(os.path.join(exp_dir, "training_log.json"), "w", encoding="utf-8") as f:
        json.dump(log_info, f, indent=2)

    preds_df = pd.DataFrame(
        {
            "date": seq_bundle["dates_test"],
            "y_true": y_test,
            "y_pred": y_pred_test,
            "model": experiment_name,
        }
    )
    preds_df.to_csv(os.path.join(exp_dir, "test_predictions.csv"), index=False)

    return {
        "predictions_df": preds_df,
        "val_pred": y_pred_val,
        "y_val": y_val,
        "log": log_info,
    }

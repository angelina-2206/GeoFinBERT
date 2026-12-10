"""
Feature Attribution & Interpretability for Trained GPR-LSTM Models (Part 10 & Draft.pdf Sec 4.6):
  - Permutation Feature Importance (MSE increase when shuffling feature f across test samples)
  - SHAP KernelExplainer feature attribution on flattened sequence windows
  - Crisis vs Normal feature attribution separation
Note: Strictly distinguishes neural-network feature attribution from econometric coefficients!
"""

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import torch

from geofinbert.forecasting.lstm_model import MultivariateGPRLSTM


def compute_permutation_importance(
    model: MultivariateGPRLSTM,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute test-set MSE increase when permuting each input feature across time steps."""
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)

    with torch.no_grad():
        base_pred = model(torch.from_numpy(X_test.astype(np.float32)).to(device)).cpu().numpy()
    base_mse = float(np.mean((y_test - base_pred) ** 2))

    rows = []
    for j, fname in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            perm_idx = rng.permutation(len(X_test))
            X_perm[:, :, j] = X_perm[perm_idx, :, j]
            with torch.no_grad():
                p = model(torch.from_numpy(X_perm.astype(np.float32)).to(device)).cpu().numpy()
            deltas.append(float(np.mean((y_test - p) ** 2)) - base_mse)
        rows.append({
            "feature": fname,
            "baseline_mse": round(base_mse, 8),
            "importance_mean_mse_increase": round(float(np.mean(deltas)), 8),
            "importance_std": round(float(np.std(deltas)), 8),
        })
    return pd.DataFrame(rows).sort_values("importance_mean_mse_increase", ascending=False).reset_index(drop=True)


def compute_shap_importance_lstm(
    model: MultivariateGPRLSTM,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: List[str],
    nsamples: int = 80,
) -> pd.DataFrame:
    """
    Compute SHAP feature attributions over flattened [N, T*F] inputs and aggregate
    mean |SHAP| per feature across all time steps. Falls back gracefully if shap fails.
    """
    try:
        import shap
    except ImportError:
        return pd.DataFrame({"status": ["shap library not installed"]})

    device = next(model.parameters()).device
    model.eval()
    T, F = X_explain.shape[1], X_explain.shape[2]

    def _predict_flat(x_flat: np.ndarray) -> np.ndarray:
        x_seq = x_flat.reshape(-1, T, F).astype(np.float32)
        with torch.no_grad():
            return model(torch.from_numpy(x_seq).to(device)).cpu().numpy()

    bg = X_background[: min(20, len(X_background))].reshape(-1, T * F)
    ex = X_explain[: min(30, len(X_explain))].reshape(-1, T * F)

    explainer = shap.KernelExplainer(_predict_flat, bg)
    shap_vals = explainer.shap_values(ex, nsamples=nsamples, silent=True)
    shap_3d = np.asarray(shap_vals).reshape(len(ex), T, F)
    mean_abs = np.mean(np.abs(shap_3d), axis=(0, 1))
    mean_signed = np.mean(shap_3d, axis=(0, 1))

    return pd.DataFrame({
        "feature": feature_names,
        "shap_mean_abs": np.round(mean_abs, 6),
        "shap_mean_signed": np.round(mean_signed, 6),
    }).sort_values("shap_mean_abs", ascending=False).reset_index(drop=True)

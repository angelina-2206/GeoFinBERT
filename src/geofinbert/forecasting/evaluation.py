"""
Forecast Evaluation Metrics (Draft.pdf Eq. 8a-8c & Part 9):
- Return forecasts: MAE, RMSE, Directional Accuracy (never MAPE near zero)
- Price-level forecasts: MAE, RMSE, MAPE (strictly positive prices only)
- Volatility forecasts: MAE, RMSE, QLIKE, VaR exceedance rate
- Statistical significance: Diebold-Mariano, Clark-West, Model Confidence Set
"""

import numpy as np
from geofinbert.evaluation.forecast_metrics import (
    evaluate_return_forecast,
    evaluate_volatility_forecast,
    diebold_mariano_test,
    clark_west_test,
    model_confidence_set,
    tag_crisis_regimes,
)
from geofinbert.volatility.evaluation import evaluate_var_violations


def evaluate_price_level_forecast(y_true_price: np.ndarray, y_pred_price: np.ndarray) -> dict:
    """Compute MAE, RMSE, and MAPE exclusively on strictly positive price levels (Draft.pdf Eq. 8b)."""
    yt = np.asarray(y_true_price, dtype=float)
    yp = np.asarray(y_pred_price, dtype=float)
    valid = yt > 1e-6
    yt, yp = yt[valid], yp[valid]
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err / yt)) * 100.0)
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "mape_pct": round(mape, 4), "n": int(len(yt))}


__all__ = [
    "evaluate_return_forecast",
    "evaluate_volatility_forecast",
    "evaluate_price_level_forecast",
    "evaluate_var_violations",
    "diebold_mariano_test",
    "clark_west_test",
    "model_confidence_set",
    "tag_crisis_regimes",
]

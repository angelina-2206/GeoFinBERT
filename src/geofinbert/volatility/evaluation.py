"""Volatility Forecast Evaluation: MAE, RMSE, QLIKE, and VaR Violation Rate (Part 9)."""

from typing import Dict
import numpy as np
from scipy import stats


def evaluate_var_violations(
    realized_returns: np.ndarray,
    forecast_vol: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Compute 1-step Gaussian parametric VaR exceedance rate & Kupiec (1995) POF LR test.
    Expects `realized_returns` and `forecast_vol` in identical units.
    """
    r = np.asarray(realized_returns, dtype=float)
    vol = np.clip(np.asarray(forecast_vol, dtype=float), 1e-8, None)
    z_alpha = float(stats.norm.ppf(alpha))  # e.g. -1.6449 for 5% VaR
    var_bound = z_alpha * vol
    violations = (r < var_bound).astype(int)
    n = len(violations)
    x = int(violations.sum())
    if n < 5:
        return {"var_violation_rate": np.nan, "kupiec_lr": np.nan, "kupiec_p": np.nan}

    p_hat = x / n
    # Kupiec likelihood ratio
    eps = 1e-10
    p_hat_c = min(max(p_hat, eps), 1.0 - eps)
    ll_null = (n - x) * np.log(1.0 - alpha) + x * np.log(alpha)
    ll_alt = (n - x) * np.log(1.0 - p_hat_c) + x * np.log(p_hat_c)
    lr = float(max(0.0, -2.0 * (ll_null - ll_alt)))
    pval = float(stats.chi2.sf(lr, df=1))
    return {
        "var_target_alpha": alpha,
        "var_violation_rate": round(float(p_hat), 4),
        "var_violations_count": x,
        "kupiec_lr_stat": round(lr, 4),
        "kupiec_p_value": round(pval, 4),
    }

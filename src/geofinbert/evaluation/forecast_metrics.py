"""
Phase 9 & 10 Forecasting Evaluation Metrics, Crisis Stratification,
and Formal Statistical Significance Tests:
  - Return Metrics: MAE, RMSE, Directional Accuracy
  - Volatility Metrics: MAE, RMSE, QLIKE
  - Diebold-Mariano (DM) test with Harvey-Leybourne-Newbold correction
  - Clark-West (CW) test for nested models
  - Model Confidence Set (MCS) via block bootstrap
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def evaluate_return_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and Directional Accuracy (%) for return forecasts."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    da = float(np.mean((yt >= 0) == (yp >= 0)) * 100.0)
    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "directional_accuracy_pct": round(da, 2),
        "n": int(len(yt)),
    }


def evaluate_volatility_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute MAE, RMSE, and QLIKE loss for realized volatility forecasts.
    QLIKE(sigma^2_true, sigma^2_pred) = mean( y_t / f_t - ln(y_t / f_t) - 1 ) on variances.
    """
    yt = np.clip(np.asarray(y_true, dtype=float), 1e-8, None)
    yp = np.clip(np.asarray(y_pred, dtype=float), 1e-8, None)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var_t = yt ** 2
    var_p = yp ** 2
    ratio = np.clip(var_t / var_p, 1e-8, 1e6)
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))
    return {
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "qlike": round(qlike, 6),
        "n": int(len(yt)),
    }


def _loss_differential(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    loss_type: str = "mse",
) -> np.ndarray:
    """Compute d_t = L(e_1) - L(e_2). Negative mean d_t implies Model 1 beats Model 2."""
    yt = np.asarray(y_true, dtype=float)
    p1 = np.asarray(y_pred_1, dtype=float)
    p2 = np.asarray(y_pred_2, dtype=float)
    if loss_type == "mae":
        return np.abs(yt - p1) - np.abs(yt - p2)
    elif loss_type == "qlike":
        vt = np.clip(yt, 1e-8, None) ** 2
        v1 = np.clip(p1, 1e-8, None) ** 2
        v2 = np.clip(p2, 1e-8, None) ** 2
        r1 = np.clip(vt / v1, 1e-8, 1e6)
        r2 = np.clip(vt / v2, 1e-8, 1e6)
        l1 = r1 - np.log(r1) - 1.0
        l2 = r2 - np.log(r2) - 1.0
        return l1 - l2
    return (yt - p1) ** 2 - (yt - p2) ** 2


def diebold_mariano_test(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
    loss_type: str = "mse",
    h: int = 1,
) -> Dict[str, Any]:
    """
    Two-sided Diebold-Mariano test with Newey-West HAC variance (maxlags=max(h-1, 1))
    and Harvey-Leybourne-Newbold (1997) small-sample correction.
    Negative DM stat indicates `y_pred_1` achieves lower loss than `y_pred_2`.
    """
    import statsmodels.api as sm

    d = _loss_differential(y_true, y_pred_1, y_pred_2, loss_type=loss_type)
    T = len(d)
    if T < 5:
        return {"dm_stat": None, "p_value": None, "mean_loss_diff": float(np.mean(d))}

    mean_d = float(np.mean(d))
    hac_lags = max(int(h) - 1, 1)
    hln_factor = np.sqrt((T + 1.0 - 2.0 * h + h * (h - 1.0) / T) / T)

    # Plain variance baseline (lag=0) kept solely for transparency comparison
    se_plain = np.sqrt(max(float(np.var(d, ddof=1)) / T, 1e-16))
    dm_plain = float((mean_d / se_plain) * hln_factor)
    p_plain = float(2.0 * stats.t.sf(np.abs(dm_plain), df=max(T - 1, 1)))

    # Conservative Newey-West HAC variance with maxlags=max(h-1, 1)
    try:
        res_hac = sm.OLS(d, np.ones(T)).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
        se_hac = max(float(res_hac.bse[0]), 1e-16)
    except Exception:
        se_hac = se_plain

    dm_hln = float((mean_d / se_hac) * hln_factor)
    p_val = float(2.0 * stats.t.sf(np.abs(dm_hln), df=max(T - 1, 1)))
    return {
        "dm_stat": round(dm_hln, 4),
        "p_value": round(p_val, 4),
        "dm_stat_plain": round(dm_plain, 4),
        "p_value_plain": round(p_plain, 4),
        "var_type": f"Newey-West HAC (maxlags={hac_lags})",
        "mean_loss_diff": round(mean_d, 6),
        "significant_5pct": bool(p_val < 0.05),
    }


def clark_west_test(
    y_true: np.ndarray,
    y_pred_restricted: np.ndarray,
    y_pred_unrestricted: np.ndarray,
    h: int = 1,
) -> Dict[str, Any]:
    """
    Clark & West (2007) MSPE-adjusted test for nested models using Newey-West HAC SEs.
    H0: Equal predictive ability (restricted model == unrestricted nested model).
    H1: Larger unrestricted model has strictly lower population MSPE (one-sided positive CW stat).
    """
    import statsmodels.api as sm

    yt = np.asarray(y_true, dtype=float)
    y1 = np.asarray(y_pred_restricted, dtype=float)
    y2 = np.asarray(y_pred_unrestricted, dtype=float)
    T = len(yt)
    if T < 5:
        return {"cw_stat": None, "p_value_one_sided": None}

    f_t = (yt - y1) ** 2 - ((yt - y2) ** 2 - (y1 - y2) ** 2)
    mean_f = float(np.mean(f_t))
    hac_lags = max(int(h) - 1, 1)
    try:
        res_hac = sm.OLS(f_t, np.ones(T)).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
        se_f = max(float(res_hac.bse[0]), 1e-16)
    except Exception:
        se_f = max(float(np.std(f_t, ddof=1) / np.sqrt(T)), 1e-16)
    cw_stat = mean_f / se_f
    p_val = float(stats.norm.sf(cw_stat))
    return {
        "cw_stat": round(float(cw_stat), 4),
        "p_value_one_sided": round(p_val, 4),
        "var_type": f"Newey-West HAC (maxlags={hac_lags})",
        "significant_5pct": bool(p_val < 0.05),
    }


def model_confidence_set(
    loss_df: pd.DataFrame,
    alpha: float = 0.10,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Hansen, Lunde, and Nason (2011) Model Confidence Set (MCS) T_R range statistic
    with circular block bootstrap. Returns surviving models and elimination order.
    """
    rng = np.random.default_rng(seed)
    models = list(loss_df.columns)
    T = len(loss_df)
    if T < 10 or len(models) < 2:
        return {"mcs_models": models, "eliminated": [], "p_values": {m: 1.0 for m in models}}

    remaining = list(models)
    p_values: Dict[str, float] = {}
    eliminated: List[str] = []
    block_len = max(2, int(np.cbrt(T)))

    while len(remaining) > 1:
        L = loss_df[remaining].values  # [T, M]
        M = L.shape[1]
        d_ij = L[:, :, None] - L[:, None, :]  # [T, M, M]
        d_bar = d_ij.mean(axis=0)  # [M, M]

        # Circular block bootstrap variance of d_ij
        boot_stats = []
        n_blocks = int(np.ceil(T / block_len))
        for _ in range(n_boot):
            starts = rng.integers(0, T, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + block_len) % T for s in starts])[:T]
            d_boot = d_ij[idx].mean(axis=0)
            boot_stats.append(d_boot - d_bar)
        boot_arr = np.asarray(boot_stats)  # [B, M, M]
        se_ij = np.sqrt(np.mean(boot_arr ** 2, axis=0))
        se_ij = np.where(se_ij < 1e-12, 1e-12, se_ij)

        t_ij = np.abs(d_bar) / se_ij
        np.fill_diagonal(t_ij, 0.0)
        t_r = float(np.max(t_ij))

        boot_t_r = np.max(np.abs(boot_arr) / se_ij[None, :, :], axis=(1, 2))
        p_val = float(np.mean(boot_t_r >= t_r))

        # Worst model via average relative loss
        avg_d_i = d_bar.mean(axis=1)
        worst_idx = int(np.argmax(avg_d_i))
        worst_model = remaining[worst_idx]
        p_values[worst_model] = round(p_val, 4)

        if p_val >= alpha:
            for m in remaining:
                p_values[m] = max(p_values.get(m, p_val), round(p_val, 4))
            break
        eliminated.append(worst_model)
        remaining.pop(worst_idx)

    if len(remaining) == 1:
        p_values[remaining[0]] = 1.0

    return {
        "alpha": alpha,
        "mcs_models": remaining,
        "eliminated": eliminated,
        "p_values": p_values,
    }


def tag_crisis_regimes(
    dates: pd.Series,
    crisis_periods: List[Dict[str, str]],
) -> pd.Series:
    """Label each date with documented Crisis Event name or 'Normal'."""
    dt = pd.to_datetime(dates)
    labels = pd.Series("Normal", index=dt.index, dtype=object)
    for cp in crisis_periods:
        mask = (dt >= pd.Timestamp(cp["start"])) & (dt <= pd.Timestamp(cp["end"]))
        labels.loc[mask] = cp["name"]
    return labels

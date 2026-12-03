"""
Phase 8 Benchmark Econometric and Machine-Learning Forecasting Models:
  - ARIMA
  - ARIMAX (with lagged GPR & GeoFinBERT exogenous predictors)
  - GARCH(1,1) & GJR-GARCH(1,1) (volatility benchmarks)
  - XGBoost (tabular lagged window matching LSTM information set)

All benchmarks operate on exact chronological test dates with zero lookahead leakage.
"""

from typing import Any, Dict, List, Optional
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_XGB = False


def run_xgboost_benchmark(
    seq_bundle: Dict[str, Any],
    seed: int = 42,
    ensure_positive: bool = False,
) -> np.ndarray:
    """
    Flatten sequence windows [N, T, F] -> [N, T*F] and train XGBoost with early stopping
    on exact chronological validation split, predicting on exact same test split.
    """
    X_tr = seq_bundle["X_train"].reshape(len(seq_bundle["X_train"]), -1)
    y_tr = seq_bundle["y_train"]
    X_va = seq_bundle["X_val"].reshape(len(seq_bundle["X_val"]), -1)
    y_va = seq_bundle["y_val"]
    X_te = seq_bundle["X_test"].reshape(len(seq_bundle["X_test"]), -1)

    if HAS_XGB:
        model = XGBRegressor(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            early_stopping_rounds=25,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        preds = model.predict(X_te)
    else:
        X_full = np.vstack([X_tr, X_va])
        y_full = np.concatenate([y_tr, y_va])
        model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.03, max_depth=4, random_state=seed
        )
        model.fit(X_full, y_full)
        preds = model.predict(X_te)
    if ensure_positive:
        preds = np.clip(preds, 1e-6, None)
    return preds.astype(np.float32)


def run_arima_arimax_benchmark(
    df: pd.DataFrame,
    target_col: str,
    test_dates: pd.DatetimeIndex,
    exog_cols: Optional[List[str]] = None,
    order: tuple = (1, 0, 1),
    ensure_positive: bool = False,
) -> np.ndarray:
    """
    Expanding-window one-step-ahead ARIMA / ARIMAX forecast aligned strictly to `test_dates`.
    Each forecast for row t uses parameters fit strictly on rows <= t - 1 (or frozen pre-test fit + filter).
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    test_set = set(pd.to_datetime(test_dates))

    first_test_date = min(test_set)
    train_slice = work[work["date"] < first_test_date]
    valid_exog: List[str] = []
    if exog_cols:
        valid_exog = [c for c in exog_cols if c in work.columns and train_slice[c].notna().sum() >= 10]
        if valid_exog:
            med = train_slice[valid_exog].median().fillna(0.0)
            work[valid_exog] = work[valid_exog].fillna(med)

    preds = []
    # Fit initial parameter vector on pre-test history and update out-of-sample one step at a time
    hist_mask = (work["date"] < first_test_date) & work[target_col].notna()
    y_hist = work.loc[hist_mask, target_col].values.astype(float)
    x_hist = work.loc[hist_mask, valid_exog].values.astype(float) if valid_exog else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit_res = ARIMA(y_hist, exog=x_hist, order=order).fit()
        except Exception:
            fit_res = ARIMA(y_hist, order=(1, 0, 0)).fit()
            valid_exog = []

        test_rows = work[work["date"].isin(test_set)]
        for _, row in test_rows.iterrows():
            x_next = row[valid_exog].values.astype(float).reshape(1, -1) if valid_exog else None
            try:
                fc = fit_res.forecast(steps=1, exog=x_next)[0]
            except Exception:
                fc = float(np.nanmean(y_hist[-5:]))
            if ensure_positive:
                fc = max(float(fc), 1e-6)
            preds.append(float(fc))
            if not np.isnan(row[target_col]):
                try:
                    fit_res = fit_res.append([float(row[target_col])], exog=x_next)
                except Exception:
                    pass

    return np.asarray(preds, dtype=np.float32)


def run_garch_volatility_benchmark(
    df: pd.DataFrame,
    return_col: str,
    test_dates: pd.DatetimeIndex,
    gjr: bool = False,
) -> np.ndarray:
    """
    Expanding-window GARCH(1,1) or GJR-GARCH(1,1) conditional volatility forecast
    aligned strictly to `test_dates`.
    Returns 1-step ahead conditional standard deviation in same scale as `return_col`.
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    test_list = sorted(pd.to_datetime(test_dates).tolist())

    preds = []
    scale = 100.0  # Scale returns to percentage for arch numerical stability
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dt in test_list:
            sub = work[work["date"] < dt][return_col].dropna().values * scale
            if len(sub) < 25:
                preds.append(float(np.nanstd(sub / scale)) if len(sub) > 1 else 1e-3)
                continue
            try:
                o_val = 1 if gjr else 0
                am = arch_model(sub, vol="Garch", p=1, o=o_val, q=1, mean="Constant", dist="normal")
                res = am.fit(disp="off", show_warning=False)
                fc_var = float(res.forecast(horizon=1, reindex=False).variance.values[-1, 0])
                fc_vol = np.sqrt(max(fc_var, 1e-10)) / scale
            except Exception:
                fc_vol = float(np.std(sub[-6:] / scale))
            preds.append(max(fc_vol, 1e-6))

    return np.asarray(preds, dtype=np.float32)

"""
Controlled 5-Model Ablation, Feature-Matched Sentiment Control, H6 GARCH Asymmetry Export,
Econometric/ML Benchmark Runner & Statistical Tests (DM vs LSTM-Base AND DM vs No-Change).
"""

import json
from typing import Any, Dict, List, Optional
import os
import numpy as np
import pandas as pd

from geofinbert.forecasting.lstm_model import build_chronological_sequences, train_and_evaluate_lstm
from geofinbert.forecasting.training import train_and_evaluate_transformer
from geofinbert.forecasting.benchmarks import run_arima_arimax_benchmark, run_xgboost_benchmark
from geofinbert.forecasting.evaluation import (
    evaluate_return_forecast,
    evaluate_volatility_forecast,
    evaluate_var_violations,
    diebold_mariano_test,
    clark_west_test,
)
from geofinbert.volatility.garch import forecast_garch_family
from geofinbert.volatility.gjr_garch import forecast_gjr_garch
from geofinbert.volatility.har import forecast_har_rv
from geofinbert.analysis.crisis import classify_documented_regimes


ABLATION_GROUPS: List[tuple] = [
    ("LSTM-Base", ["commodity"], "us_uk"),
    ("LSTM-GPR", ["commodity", "gpr"], "us_uk"),
    ("LSTM-Sentiment", ["commodity", "sentiment"], "us_uk"),
    ("LSTM-Sentiment-US-only", ["commodity", "sentiment"], "us_only"),
    ("LSTM-Sentiment-UK-only", ["commodity", "sentiment"], "uk_only"),
    ("GPR-LSTM", ["commodity", "gpr", "sentiment"], "us_uk"),
    ("GPR-LSTM-Extended", ["commodity", "gpr", "sentiment", "macro", "global"], "us_uk"),
]

# Non-variance linear/tree level models omit QLIKE (reported for positive variance models only)
LINEAR_NON_VARIANCE_MODELS = {"No-Change", "ARIMA", "ARIMAX", "XGBoost"}


def get_ablation_feature_cols(df: pd.DataFrame, commodity: str, groups: List[str], sent_scope: str = "us_uk") -> List[str]:
    cols: List[str] = []
    if "commodity" in groups:
        for c in (f"{commodity}_ret_pct", f"{commodity}_vol_3m", f"{commodity}_rv_monthly", f"{commodity}_return", f"{commodity}_vol_3m_us"):
            if c in df.columns and c not in cols:
                cols.append(c)
    if "gpr" in groups:
        for c in ("gpr_global", "gprt", "gpra", "gpr_us", "gpr_uk"):
            if c in df.columns and c not in cols:
                cols.append(c)
    if "sentiment" in groups:
        if sent_scope == "us_only":
            prefixes = ("us_", "US_SENT")
        elif sent_scope == "uk_only":
            prefixes = ("uk_", "UK_SENT")
        else:
            prefixes = ("us_", "uk_", "US_SENT", "UK_SENT")
        for c in df.columns:
            if (c.startswith(prefixes) or c in ("US_SENT", "UK_SENT")) and "10y" not in c and "cpi" not in c and "epu" not in c and "interest" not in c and "baa" not in c and "hy_" not in c and "fx_" not in c and "sov" not in c and "inflation" not in c:
                if c not in cols:
                    cols.append(c)
    if "macro" in groups:
        for c in ("us_inflation_yoy", "uk_inflation_yoy", "us_interest_rate", "uk_interest_rate", "uk_fx_gbp_per_usd", "us_baa_10y_spread"):
            if c in df.columns and c not in cols:
                cols.append(c)
    if "global" in groups:
        for c in ("vix", "dxy_ret_pct", "epu_us"):
            if c in df.columns and c not in cols:
                cols.append(c)
    return cols


def run_no_change_benchmark(df: pd.DataFrame, current_col: str, test_dates: pd.DatetimeIndex) -> np.ndarray:
    """Random-walk / persistence benchmark: y_hat_{t+1} = y_t (exact no-change baseline)."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    sub = work.set_index("date").reindex(pd.to_datetime(test_dates))
    vals = pd.to_numeric(sub[current_col], errors="coerce").fillna(0.0).values
    return vals.astype(np.float32)


def _create_feature_matched_permuted_control(
    global_df: pd.DataFrame,
    sentiment_cols: List[str],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create exact dimensionality-matched control dataframe by permuting sentiment columns
    across dates (preserving exact marginal distribution & parameter count while removing timing signal).
    """
    rng = np.random.default_rng(seed)
    ctrl_df = global_df.copy()
    perm_idx = rng.permutation(len(ctrl_df))
    for c in sentiment_cols:
        if c in ctrl_df.columns:
            ctrl_df[c] = ctrl_df[c].iloc[perm_idx].values
    return ctrl_df


def run_complete_global_ablation_and_benchmarks(
    global_df: pd.DataFrame,
    splits: Dict[str, str],
    seq_len: int = 12,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    max_epochs: int = 80,
    patience: int = 10,
    checkpoint_dir: str = "models/checkpoints/gpr_lstm",
    out_dir: str = "reports/ablation",
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Execute the complete controlled ablation study (Draft.pdf Table 2 & 3) on Global dataset G_t.
    """
    os.makedirs(out_dir, exist_ok=True)
    metric_rows, stat_rows, crisis_rows = [], [], []
    h6_param_rows, h6_summary_rows, scale_check_rows = [], [], []

    for commodity in ("gold", "oil"):
        for task in ("return", "volatility"):
            cur_col = f"{commodity}_ret_pct" if task == "return" else (f"{commodity}_rv_monthly" if f"{commodity}_rv_monthly" in global_df.columns else f"{commodity}_vol_3m")
            target_col = f"target_{commodity}_ret_next" if task == "return" else f"target_{commodity}_rv_next"
            ensure_pos = task == "volatility"
            eval_fn = evaluate_return_forecast if task == "return" else evaluate_volatility_forecast
            loss_type = "qlike" if task == "volatility" else "mse"

            if target_col not in global_df.columns or global_df[target_col].notna().sum() < seq_len + 30:
                continue

            preds_map: Dict[str, np.ndarray] = {}
            y_test_ref: Optional[np.ndarray] = None
            test_dates_ref: Optional[pd.DatetimeIndex] = None
            ext_bundle = None

            for m_name, grp, s_scope in ABLATION_GROUPS:
                feats = get_ablation_feature_cols(global_df, commodity, grp, sent_scope=s_scope)
                if not feats:
                    continue
                bundle = build_chronological_sequences(
                    global_df, feats, target_col, seq_len=seq_len,
                    train_end=splits["train_end"], val_start=splits["val_start"],
                    val_end=splits["val_end"], test_start=splits["test_start"], test_end=splits["test_end"],
                )
                if len(bundle["X_test"]) < 5 or len(bundle["X_train"]) < 10:
                    continue
                res = train_and_evaluate_lstm(
                    bundle, experiment_name=f"global_seq{seq_len}_{commodity}_{task}_{m_name}",
                    checkpoint_dir=checkpoint_dir, hidden_dim=hidden_dim, num_layers=num_layers,
                    dropout=dropout, max_epochs=max_epochs, patience=patience, ensure_positive=ensure_pos, seed=seed,
                )
                yp = res["predictions_df"]["y_pred"].values
                yt = res["predictions_df"]["y_true"].values
                y_test_ref = yt
                test_dates_ref = pd.to_datetime(res["predictions_df"]["date"])
                preds_map[m_name] = yp
                if m_name == "GPR-LSTM-Extended":
                    ext_bundle = bundle

                row = eval_fn(yt, yp)
                row.update({"commodity": commodity, "task": task, "model": m_name, "seq_len": seq_len, "n_features": bundle["X_train"].shape[-1]})
                metric_rows.append(row)

            # Feature-matched control for LSTM-Sentiment (exact same n_features, permuted sentiment timing)
            sent_feats_all = get_ablation_feature_cols(global_df, commodity, ["commodity", "sentiment"], sent_scope="us_uk")
            only_sent = [c for c in sent_feats_all if c not in get_ablation_feature_cols(global_df, commodity, ["commodity"])]
            if sent_feats_all and only_sent:
                ctrl_df = _create_feature_matched_permuted_control(global_df, only_sent, seed=seed)
                ctrl_bundle = build_chronological_sequences(
                    ctrl_df, sent_feats_all, target_col, seq_len=seq_len,
                    train_end=splits["train_end"], val_start=splits["val_start"],
                    val_end=splits["val_end"], test_start=splits["test_start"], test_end=splits["test_end"],
                )
                if len(ctrl_bundle["X_test"]) >= 5:
                    cres = train_and_evaluate_lstm(
                        ctrl_bundle, experiment_name=f"global_seq{seq_len}_{commodity}_{task}_LSTM-Sentiment-MatchedControl",
                        checkpoint_dir=checkpoint_dir, hidden_dim=hidden_dim, num_layers=num_layers,
                        dropout=dropout, max_epochs=max_epochs, patience=patience, ensure_positive=ensure_pos, seed=seed,
                    )
                    yp_c = cres["predictions_df"]["y_pred"].values
                    yt_c = cres["predictions_df"]["y_true"].values
                    preds_map["LSTM-Sentiment-MatchedControl"] = yp_c
                    crow = eval_fn(yt_c, yp_c)
                    crow.update({"commodity": commodity, "task": task, "model": "LSTM-Sentiment-MatchedControl", "seq_len": seq_len, "n_features": ctrl_bundle["X_train"].shape[-1]})
                    metric_rows.append(crow)

            if y_test_ref is None or test_dates_ref is None:
                continue

            if ext_bundle is not None:
                tr_res = train_and_evaluate_transformer(
                    ext_bundle, experiment_name=f"global_seq{seq_len}_{commodity}_{task}_Transformer",
                    checkpoint_dir=checkpoint_dir, max_epochs=max_epochs, patience=patience, ensure_positive=ensure_pos, seed=seed,
                )
                preds_map["Transformer"] = tr_res["predictions_df"]["y_pred"].values
                preds_map["XGBoost"] = run_xgboost_benchmark(ext_bundle, seed=seed, ensure_positive=ensure_pos)

            preds_map["No-Change"] = run_no_change_benchmark(global_df, cur_col, test_dates_ref)
            preds_map["ARIMA"] = run_arima_arimax_benchmark(global_df, target_col, test_dates_ref, exog_cols=None, ensure_positive=ensure_pos)
            exog_a = get_ablation_feature_cols(global_df, commodity, ["gpr", "sentiment"], sent_scope="us_uk")[:6]
            preds_map["ARIMAX"] = run_arima_arimax_benchmark(global_df, target_col, test_dates_ref, exog_cols=exog_a, ensure_positive=ensure_pos)

            if task == "volatility":
                ret_col = f"{commodity}_ret_pct"
                g1 = forecast_garch_family(global_df, ret_col, test_dates_ref, vol_type="GARCH", mean_type="Constant", asset_name=commodity)
                g2 = forecast_garch_family(global_df, ret_col, test_dates_ref, vol_type="GARCH", mean_type="AR", asset_name=commodity)
                ge = forecast_garch_family(global_df, ret_col, test_dates_ref, vol_type="EGARCH", mean_type="Constant", asset_name=commodity)
                gjr = forecast_gjr_garch(global_df, ret_col, test_dates_ref, asset_name=commodity)

                preds_map["GARCH(1,1)"] = g1["predictions"]
                preds_map["ARIMA-GARCH"] = g2["predictions"]
                preds_map["EGARCH(1,1)"] = ge["predictions"]
                preds_map["GJR-GARCH(1,1)"] = gjr["predictions"]
                preds_map["HAR-RV"] = forecast_har_rv(global_df, cur_col, target_col, test_dates_ref, exog_cols=None)
                preds_map["HAR-RV-X"] = forecast_har_rv(global_df, cur_col, target_col, test_dates_ref, exog_cols=exog_a)

                # Save Hypothesis H6 Asymmetry & Parameter Estimates
                h6_param_rows.extend(ge.get("param_table", []))
                h6_param_rows.extend(gjr.get("param_table", []))
                if gjr.get("leverage_test"):
                    h6_summary_rows.append(gjr["leverage_test"])
                for p in ge.get("param_table", []):
                    if "gamma" in p["parameter"].lower():
                        h6_summary_rows.append({
                            "asset": commodity,
                            "model": "EGARCH(1,1)",
                            "gamma_1": p["coef"],
                            "gamma_se": p["std_err"],
                            "gamma_tstat": p["t_stat"],
                            "gamma_pvalue": p["p_value"],
                            "asymmetric_leverage_significant": bool(p["p_value"] < 0.05),
                            "cov_type": p.get("cov_type", "Bollerslev-Wooldridge Robust QMLE"),
                        })

                # Volatility target vs GARCH/HAR scale check
                for vname in ("GARCH(1,1)", "ARIMA-GARCH", "EGARCH(1,1)", "GJR-GARCH(1,1)", "HAR-RV", "HAR-RV-X"):
                    arr = preds_map[vname]
                    scale_check_rows.append({
                        "commodity": commodity,
                        "target_col": target_col,
                        "model": vname,
                        "y_true_mean": round(float(np.mean(y_test_ref)), 4),
                        "y_true_std": round(float(np.std(y_test_ref)), 4),
                        "y_pred_mean": round(float(np.mean(arr)), 4),
                        "y_pred_min": round(float(np.min(arr)), 4),
                        "y_pred_max": round(float(np.max(arr)), 4),
                        "mean_ratio_true_over_pred": round(float(np.mean(y_test_ref) / max(np.mean(arr), 1e-8)), 4),
                    })

            for bname in ("No-Change", "ARIMA", "ARIMAX", "GARCH(1,1)", "ARIMA-GARCH", "EGARCH(1,1)", "GJR-GARCH(1,1)", "HAR-RV", "HAR-RV-X", "XGBoost", "Transformer"):
                if bname in preds_map and len(preds_map[bname]) == len(y_test_ref):
                    mr = eval_fn(y_test_ref, preds_map[bname])
                    # Remove QLIKE for linear/non-variance models per standard econometric practice
                    if task == "volatility" and bname in LINEAR_NON_VARIANCE_MODELS:
                        mr["qlike"] = np.nan
                    mr.update({"commodity": commodity, "task": task, "model": bname, "seq_len": seq_len, "n_features": np.nan})
                    if task == "volatility":
                        ret_series = global_df.set_index("date").reindex(test_dates_ref)[f"{commodity}_ret_pct"].fillna(0.0).values
                        var_res = evaluate_var_violations(ret_series, preds_map[bname], alpha=0.05)
                        mr.update({"var_violation_rate": var_res.get("var_violation_rate")})
                    metric_rows.append(mr)

            pred_out = pd.DataFrame({"date": test_dates_ref, "y_true": y_test_ref})
            for k, v in preds_map.items():
                if len(v) == len(pred_out):
                    pred_out[k] = v
            reg = classify_documented_regimes(pred_out["date"])
            pred_out = pd.concat([pred_out, reg], axis=1)
            pred_out.to_csv(os.path.join(out_dir, f"predictions_{commodity}_{task}.csv"), index=False)

            # Diebold-Mariano & Clark-West against BOTH LSTM-Base and No-Change
            for base_name in ("LSTM-Base", "No-Change"):
                if base_name not in preds_map:
                    continue
                base_p = preds_map[base_name]
                for mname, mp in preds_map.items():
                    if mname == base_name or len(mp) != len(y_test_ref):
                        continue
                    use_loss = "mse" if (task == "volatility" and (base_name in LINEAR_NON_VARIANCE_MODELS or mname in LINEAR_NON_VARIANCE_MODELS)) else loss_type
                    dm = diebold_mariano_test(y_test_ref, mp, base_p, loss_type=use_loss)
                    cw = clark_west_test(y_test_ref, base_p, mp) if ("LSTM" in mname and base_name == "LSTM-Base") else {}
                    stat_rows.append({
                        "commodity": commodity, "task": task, "model": mname, "baseline": base_name,
                        "loss_fn": use_loss,
                        "dm_stat": dm.get("dm_stat"), "dm_pvalue": dm.get("p_value"),
                        "dm_stat_plain": dm.get("dm_stat_plain"), "dm_pvalue_plain": dm.get("p_value_plain"),
                        "dm_var_type": dm.get("var_type"),
                        "cw_stat": cw.get("cw_stat"), "cw_pvalue": cw.get("p_value_one_sided"),
                    })

            for reg_lbl, rmask in [
                ("Geopolitical_Crisis", pred_out["is_geopolitical_crisis"] == True),
                ("Normal_Periods", pred_out["shock_type"] == "normal"),
            ]:
                if rmask.sum() >= 3:
                    for mname, mp in preds_map.items():
                        if len(mp) == len(pred_out):
                            cr = eval_fn(y_test_ref[rmask.values], mp[rmask.values])
                            if task == "volatility" and mname in LINEAR_NON_VARIANCE_MODELS:
                                cr["qlike"] = np.nan
                            cr.update({"commodity": commodity, "task": task, "regime": reg_lbl, "model": mname})
                            crisis_rows.append(cr)

    m_df = pd.DataFrame(metric_rows)
    s_df = pd.DataFrame(stat_rows)
    c_df = pd.DataFrame(crisis_rows)
    m_df.to_csv(os.path.join(out_dir, "ablation_benchmark_metrics.csv"), index=False)
    s_df.to_csv(os.path.join(out_dir, "diebold_mariano_clark_west.csv"), index=False)
    if not s_df.empty:
        s_df[s_df["baseline"] == "No-Change"].to_csv(os.path.join(out_dir, "diebold_mariano_vs_no_change.csv"), index=False)
    c_df.to_csv(os.path.join(out_dir, "crisis_vs_normal_metrics.csv"), index=False)

    if h6_param_rows:
        pd.DataFrame(h6_param_rows).to_csv(os.path.join(out_dir, "h6_garch_asymmetry_params.csv"), index=False)
    if h6_summary_rows:
        pd.DataFrame(h6_summary_rows).to_csv(os.path.join(out_dir, "h6_garch_asymmetry_tests.csv"), index=False)
        with open(os.path.join(out_dir, "h6_garch_asymmetry_tests.json"), "w", encoding="utf-8") as f:
            json.dump(h6_summary_rows, f, indent=2)
    if scale_check_rows:
        pd.DataFrame(scale_check_rows).to_csv(os.path.join(out_dir, "volatility_target_scale_check.csv"), index=False)

    return {"metrics": m_df, "stats": s_df, "crisis": c_df}

"""
Phase 7, 8, 9 & 10 End-to-End GPR-LSTM Training, Ablation Study,
Econometric/ML Benchmarking, Geographical (US/UK + 11 BRICS+) & Crisis Analysis,
and Formal Statistical Testing (Diebold-Mariano, Clark-West, MCS).
"""

import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from geofinbert.config import load_config
from geofinbert.data.archive_loader import BRICS_PLUS_COUNTRIES
from geofinbert.evaluation.forecast_metrics import (
    clark_west_test,
    diebold_mariano_test,
    evaluate_return_forecast,
    evaluate_volatility_forecast,
    model_confidence_set,
    tag_crisis_regimes,
)
from geofinbert.forecasting.benchmarks import (
    run_arima_arimax_benchmark,
    run_garch_volatility_benchmark,
    run_xgboost_benchmark,
)
from geofinbert.forecasting.lstm_model import (
    build_chronological_sequences,
    train_and_evaluate_lstm,
)
from geofinbert.utils import set_seed


def select_feature_columns(df: pd.DataFrame, commodity: str, groups: List[str], sent_scope: str = "us_uk") -> List[str]:
    """Build exact feature column list for Models A-E and sentiment geography ablations."""
    cols: List[str] = []
    # Commodity historical series (causal up to period t)
    if "commodity" in groups:
        for c in (
            f"{commodity}_return",
            f"{commodity}_return_us",
            f"{commodity}_return_uk",
            f"{commodity}_vol_3m_us",
            f"{commodity}_vol_6m_us",
            f"{commodity}_vol_5d",
            f"{commodity}_vol_21d",
            f"{commodity}_realized_vol",
        ):
            if c in df.columns and c not in cols:
                cols.append(c)

    if "gpr" in groups:
        for c in ("gpr_global", "gpr_us", "gpr_uk", "gprt", "gpra", "country_gpr"):
            if c in df.columns and c not in cols:
                cols.append(c)

    if "sentiment" in groups:
        if sent_scope == "us_only":
            prefixes = ("us_",)
        elif sent_scope == "uk_only":
            prefixes = ("uk_",)
        elif sent_scope == "us_uk":
            prefixes = ("us_", "uk_")
        else:
            prefixes = ("us_", "uk_", "brics_", "all_", f"{commodity}_topic_")
        for c in df.columns:
            if c.startswith(prefixes) and any(
                k in c for k in ("sent_mean", "sent_std", "pos_share", "neg_share", "sent_momentum", "sent_rolling_avg", "sent_ema", "sent_surprise", "article_count", "no_news_flag")
            ):
                if c not in cols:
                    cols.append(c)

    if "macro" in groups:
        for c in (
            "us_inflation_yoy", "uk_inflation_yoy", "us_interest_rate", "uk_interest_rate",
            "uk_fx_gbp_per_usd", "us_baa_10y_spread", "uk_sov_spread_vs_us",
            "inflation_yoy", "fx_usd", "interest_rate", "sovereign_risk_spread",
        ):
            if c in df.columns and c not in cols:
                cols.append(c)

    if "global" in groups:
        for c in ("vix_cboe", "emv_overall", "dxy", "dxy_broad_fred", "gepu_current", "us_epu", "uk_epu"):
            if c in df.columns and c not in cols:
                cols.append(c)

    return cols


def run_ablation_suite(
    df: pd.DataFrame,
    frequency_mode: str = "monthly",
    max_epochs: int = 100,
    seq_len_override: int = None,
) -> Dict[str, Any]:
    """Run Models A-E, US/UK/All geo-sentiment ablations, and econometric benchmarks."""
    exp_cfg = load_config("configs/experiment_config.yaml")
    model_cfg = load_config("configs/model_config.yaml")["gpr_lstm"]
    splits = exp_cfg["chronological_splits"]
    seed = exp_cfg["seed"]
    set_seed(seed)

    seq_len = seq_len_override or (
        model_cfg["sequence_length_daily"] if frequency_mode == "daily" else model_cfg["sequence_length_monthly"]
    )

    all_metrics: List[Dict[str, Any]] = []
    stat_tests: List[Dict[str, Any]] = []
    crisis_rows: List[Dict[str, Any]] = []
    pred_dir = os.path.join("reports/evaluation", frequency_mode)
    os.makedirs(pred_dir, exist_ok=True)

    for commodity in ("oil", "gold"):
        for task in ("return", "volatility"):
            target_col = f"target_{commodity}_return_next" if task == "return" else f"target_{commodity}_vol_next"
            ensure_pos = task == "volatility"
            eval_fn = evaluate_return_forecast if task == "return" else evaluate_volatility_forecast
            loss_type = "qlike" if task == "volatility" else "mse"

            if target_col not in df.columns or df[target_col].notna().sum() < 40:
                print(f"[Skip] {commodity}/{task} ({frequency_mode}): insufficient observations.")
                continue

            task_preds: Dict[str, np.ndarray] = {}
            y_test_ref: np.ndarray = None
            dates_test_ref: pd.DatetimeIndex = None

            # 1. Five Progressive Ablation Models (A through E)
            ablation_specs = [
                ("A_LSTM_Base", ["commodity"], "us_uk"),
                ("B_LSTM_GPR", ["commodity", "gpr"], "us_uk"),
                ("C_LSTM_Sentiment_US_UK", ["commodity", "sentiment"], "us_uk"),
                ("C1_LSTM_Sentiment_US_only", ["commodity", "sentiment"], "us_only"),
                ("C2_LSTM_Sentiment_UK_only", ["commodity", "sentiment"], "uk_only"),
                ("C3_LSTM_Sentiment_All_Geo", ["commodity", "sentiment"], "all_geo"),
                ("D_GPR_LSTM_US_UK", ["commodity", "gpr", "sentiment"], "us_uk"),
                ("D_GPR_LSTM_US_only", ["commodity", "gpr", "sentiment"], "us_only"),
                ("D_GPR_LSTM_UK_only", ["commodity", "gpr", "sentiment"], "uk_only"),
                ("E_Extended_GPR_LSTM", ["commodity", "gpr", "sentiment", "macro", "global"], "all_geo"),
            ]

            bundle_for_xgb = None
            for model_name, groups, s_scope in ablation_specs:
                feat_cols = select_feature_columns(df, commodity, groups, sent_scope=s_scope)
                if not feat_cols:
                    continue
                bundle = build_chronological_sequences(
                    df=df,
                    feature_cols=feat_cols,
                    target_col=target_col,
                    seq_len=seq_len,
                    train_end=splits["train_end"],
                    val_start=splits["val_start"],
                    val_end=splits["val_end"],
                    test_start=splits["test_start"],
                    test_end=splits["test_end"],
                )
                if len(bundle["X_test"]) == 0 or len(bundle["X_train"]) < 10:
                    continue

                exp_id = f"{frequency_mode}_{commodity}_{task}_{model_name}"
                res = train_and_evaluate_lstm(
                    seq_bundle=bundle,
                    experiment_name=exp_id,
                    checkpoint_dir=model_cfg["checkpoint_dir"],
                    hidden_dim=model_cfg["hidden_dim"],
                    num_layers=model_cfg["num_layers"],
                    dropout=model_cfg["dropout"],
                    learning_rate=model_cfg["learning_rate"],
                    weight_decay=model_cfg["weight_decay"],
                    batch_size=model_cfg["batch_size"],
                    max_epochs=max_epochs,
                    patience=model_cfg["early_stopping_patience"],
                    ensure_positive=ensure_pos,
                    seed=seed,
                )
                y_pred = res["predictions_df"]["y_pred"].values
                y_true = res["predictions_df"]["y_true"].values
                y_test_ref = y_true
                dates_test_ref = pd.to_datetime(res["predictions_df"]["date"])
                task_preds[model_name] = y_pred
                if model_name == "E_Extended_GPR_LSTM":
                    bundle_for_xgb = bundle

                m = eval_fn(y_true, y_pred)
                m.update({"frequency": frequency_mode, "commodity": commodity, "task": task, "model": model_name, "n_features": bundle["X_train"].shape[-1]})
                all_metrics.append(m)
                print(f"[{commodity.upper()} | {task} | {model_name}] -> {m}")

            if y_test_ref is None or dates_test_ref is None:
                continue

            # 2. Econometric & ML Benchmarks on exact same test dates
            arima_preds = run_arima_arimax_benchmark(df, target_col, dates_test_ref, exog_cols=None, ensure_positive=ensure_pos)
            task_preds["Benchmark_ARIMA"] = arima_preds
            m_ar = eval_fn(y_test_ref, arima_preds)
            m_ar.update({"frequency": frequency_mode, "commodity": commodity, "task": task, "model": "Benchmark_ARIMA", "n_features": 1})
            all_metrics.append(m_ar)

            exog_d = select_feature_columns(df, commodity, ["gpr", "sentiment"], sent_scope="us_uk")[:6]
            arimax_preds = run_arima_arimax_benchmark(df, target_col, dates_test_ref, exog_cols=exog_d, ensure_positive=ensure_pos)
            task_preds["Benchmark_ARIMAX"] = arimax_preds
            m_ax = eval_fn(y_test_ref, arimax_preds)
            m_ax.update({"frequency": frequency_mode, "commodity": commodity, "task": task, "model": "Benchmark_ARIMAX", "n_features": len(exog_d)})
            all_metrics.append(m_ax)

            if task == "volatility":
                ret_col = f"{commodity}_return" if f"{commodity}_return" in df.columns else f"{commodity}_return_us"
                if ret_col in df.columns:
                    garch_p = run_garch_volatility_benchmark(df, ret_col, dates_test_ref, gjr=False)
                    gjr_p = run_garch_volatility_benchmark(df, ret_col, dates_test_ref, gjr=True)
                    task_preds["Benchmark_GARCH"] = garch_p
                    task_preds["Benchmark_GJR_GARCH"] = gjr_p
                    for b_name, b_pred in [("Benchmark_GARCH", garch_p), ("Benchmark_GJR_GARCH", gjr_p)]:
                        mg = eval_fn(y_test_ref, b_pred)
                        mg.update({"frequency": frequency_mode, "commodity": commodity, "task": task, "model": b_name, "n_features": 1})
                        all_metrics.append(mg)

            if bundle_for_xgb is not None:
                xgb_p = run_xgboost_benchmark(bundle_for_xgb, seed=seed, ensure_positive=ensure_pos)
                task_preds["Benchmark_XGBoost"] = xgb_p
                mx = eval_fn(y_test_ref, xgb_p)
                mx.update({"frequency": frequency_mode, "commodity": commodity, "task": task, "model": "Benchmark_XGBoost", "n_features": bundle_for_xgb["X_train"].shape[-1]})
                all_metrics.append(mx)

            # Save combined predictions table
            pred_df = pd.DataFrame({"date": dates_test_ref, "y_true": y_test_ref})
            for k, v in task_preds.items():
                if len(v) == len(pred_df):
                    pred_df[k] = v
            pred_df["regime"] = tag_crisis_regimes(pred_df["date"], exp_cfg["crisis_periods"])
            pred_df.to_csv(os.path.join(pred_dir, f"predictions_{commodity}_{task}.csv"), index=False)

            # 3. Statistical Significance Tests (DM, Clark-West, MCS)
            if "A_LSTM_Base" in task_preds:
                base_p = task_preds["A_LSTM_Base"]
                for comp_name in ("B_LSTM_GPR", "C_LSTM_Sentiment_US_UK", "D_GPR_LSTM_US_UK", "E_Extended_GPR_LSTM", "Benchmark_ARIMAX", "Benchmark_XGBoost"):
                    if comp_name in task_preds and len(task_preds[comp_name]) == len(y_test_ref):
                        dm = diebold_mariano_test(y_test_ref, task_preds[comp_name], base_p, loss_type=loss_type)
                        cw = clark_west_test(y_test_ref, base_p, task_preds[comp_name]) if "LSTM" in comp_name else {}
                        stat_tests.append({
                            "frequency": frequency_mode,
                            "commodity": commodity,
                            "task": task,
                            "challenger": comp_name,
                            "baseline": "A_LSTM_Base",
                            "dm_stat": dm.get("dm_stat"),
                            "dm_pvalue": dm.get("p_value"),
                            "cw_stat": cw.get("cw_stat"),
                            "cw_pvalue": cw.get("p_value_one_sided"),
                        })

            # MCS across available models
            loss_cols = {}
            for m_k, p_arr in task_preds.items():
                if len(p_arr) == len(y_test_ref):
                    if loss_type == "qlike":
                        vt = np.clip(y_test_ref, 1e-8, None) ** 2
                        vp = np.clip(p_arr, 1e-8, None) ** 2
                        r = np.clip(vt / vp, 1e-8, 1e6)
                        loss_cols[m_k] = r - np.log(r) - 1.0
                    else:
                        loss_cols[m_k] = (y_test_ref - p_arr) ** 2
            if len(loss_cols) >= 2:
                mcs_res = model_confidence_set(pd.DataFrame(loss_cols), alpha=0.10, n_boot=300, seed=seed)
                with open(os.path.join(pred_dir, f"mcs_{commodity}_{task}.json"), "w", encoding="utf-8") as f:
                    json.dump(mcs_res, f, indent=2)

            # 4. Crisis vs Normal Period Breakdown
            for reg_group, mask in [
                ("Crisis_Periods", pred_df["regime"] != "Normal"),
                ("Normal_Periods", pred_df["regime"] == "Normal"),
            ]:
                if mask.sum() >= 3:
                    for m_k, p_arr in task_preds.items():
                        if len(p_arr) == len(pred_df):
                            mr = eval_fn(y_test_ref[mask.values], p_arr[mask.values])
                            mr.update({"frequency": frequency_mode, "commodity": commodity, "task": task, "regime": reg_group, "model": m_k})
                            crisis_rows.append(mr)

    metrics_df = pd.DataFrame(all_metrics)
    stats_df = pd.DataFrame(stat_tests)
    crisis_df = pd.DataFrame(crisis_rows)

    metrics_df.to_csv(os.path.join(pred_dir, "ablation_and_benchmark_metrics.csv"), index=False)
    stats_df.to_csv(os.path.join(pred_dir, "statistical_tests.csv"), index=False)
    crisis_df.to_csv(os.path.join(pred_dir, "crisis_vs_normal_metrics.csv"), index=False)
    return {"metrics": metrics_df, "stats": stats_df, "crisis": crisis_df}


def run_brics_country_comparison(max_epochs: int = 60) -> pd.DataFrame:
    """Layer B cross-country GPR-LSTM evaluation across all 11 BRICS+ countries."""
    panel = pd.read_parquet("data/processed/unified_brics_panel_monthly.parquet")
    exp_cfg = load_config("configs/experiment_config.yaml")
    splits = exp_cfg["chronological_splits"]
    out_dir = "reports/evaluation/brics_cross_country"
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for country in BRICS_PLUS_COUNTRIES:
        sub = panel[panel["country"] == country].copy().rename(
            columns={"Gold_Log_Return": "gold_return", "Oil_Log_Return": "oil_return", "Gold_Vol_3m": "gold_realized_vol", "Oil_Vol_3m": "oil_realized_vol"}
        )
        for commodity in ("oil", "gold"):
            target_col = f"target_{commodity}_return_next"
            feats = select_feature_columns(sub, commodity, ["commodity", "gpr", "macro", "global"], sent_scope="all_geo")
            try:
                bundle = build_chronological_sequences(
                    sub, feats, target_col, seq_len=6,
                    train_end=splits["train_end"], val_start=splits["val_start"],
                    val_end=splits["val_end"], test_start=splits["test_start"], test_end=splits["test_end"],
                )
                if len(bundle["X_test"]) < 5:
                    continue
                res = train_and_evaluate_lstm(
                    bundle, experiment_name=f"brics_{country.replace(' ', '_')}_{commodity}_ret",
                    hidden_dim=64, num_layers=2, dropout=0.2, max_epochs=max_epochs, patience=8,
                )
                m = evaluate_return_forecast(res["predictions_df"]["y_true"].values, res["predictions_df"]["y_pred"].values)
                m.update({"country": country, "commodity": commodity, "n_features": bundle["X_train"].shape[-1]})
                rows.append(m)
            except Exception as exc:
                print(f"[BRICS Skip] {country}/{commodity}: {exc}")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(out_dir, "brics_cross_country_results.csv"), index=False)
    return res_df


def main():
    parser = argparse.ArgumentParser(description="Train & Evaluate GPR-LSTM, Ablations, Benchmarks, and Cross-Country Panels")
    parser.add_argument("--mode", choices=["monthly", "daily", "both", "brics"], default="monthly")
    parser.add_argument("--max_epochs", type=int, default=80)
    parser.add_argument("--seq_len", type=int, default=None)
    args = parser.parse_args()

    if args.mode in ("monthly", "both"):
        df_m = pd.read_parquet("data/processed/unified_us_uk_monthly.parquet")
        run_ablation_suite(df_m, frequency_mode="monthly", max_epochs=args.max_epochs, seq_len_override=args.seq_len or 6)
    if args.mode in ("daily", "both"):
        d_path = "data/processed/unified_us_uk_daily.parquet"
        if os.path.exists(d_path):
            df_d = pd.read_parquet(d_path)
            run_ablation_suite(df_d, frequency_mode="daily", max_epochs=args.max_epochs, seq_len_override=args.seq_len or 30)
    if args.mode == "brics":
        run_brics_country_comparison(max_epochs=args.max_epochs)


if __name__ == "__main__":
    main()

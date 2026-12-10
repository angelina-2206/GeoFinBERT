"""Cross-Country BRICS+ Heterogeneity & US vs. UK Comparison Utilities (Part 10-11)."""

import pandas as pd


def summarize_brics_gpr_macro_sensitivity(country_reg_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot country-wise regression GPR coefficients across the 11 BRICS+ economies."""
    if country_reg_df.empty:
        return pd.DataFrame()
    sub = country_reg_df[country_reg_df["variable"] == "country_gpr"].copy()
    if sub.empty:
        return pd.DataFrame()
    return sub[["country", "specification", "dependent_var", "coef", "std_err", "p_value", "significance", "r_squared", "n_obs"]].sort_values(["dependent_var", "p_value"])

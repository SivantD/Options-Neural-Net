### Feature engineering for the options project
###
### Check the output (from the repository root):
###     python -m features.feature_engineering            # uses data/cleaned/tsla_clean.parquet
###     python -m features.feature_engineering --rebuild  # reruns the cleaning first
###
### Usage from another script:
###     from features.feature_engineering import build_features
###     feat_df = build_features(clean_df)      # clean_df from clean_options()
###
### Only row-by-row features belong here (see features/README.md).
### Fitted transforms such as scaling go in the model code, after the train/test split.

import sys

import numpy as np
import pandas as pd


def build_features(clean_df):
    """Add model features to the cleaned options DataFrame.

    Returns a copy of clean_df with the feature columns added. Never removes rows.
    """
    df = clean_df.copy()

    # TODO: planned features (definitions in features/README.md)
    #   is_call, moneyness, log_moneyness, T, mid_over_S_lag1, intrinsic_over_S, r, hist_vol
    

    return df


## -- Check outputs ----------------------------------------------------------
def load_clean_df(ticker="tsla", rebuild=False):
    """Cleaned data: the saved parquet if it exists (fast), otherwise rerun the cleaning."""
    from data_cleaning.data_cleaning import CLEAN_DIR, clean_options, save_clean_data

    path = CLEAN_DIR / f"{ticker}_clean.parquet"
    if path.exists() and not rebuild:
        print(f"Loading {path}")
        return pd.read_parquet(path)

    from build_database.read_raw import save_parq, read_db
    save_parq()
    clean_df = clean_options(read_db(ticker))
    save_clean_data(clean_df, ticker)
    return clean_df


def main():
    clean_df = load_clean_df(rebuild="--rebuild" in sys.argv)
    feat_df = build_features(clean_df)

    new_cols = [c for c in feat_df.columns if c not in clean_df.columns]
    print(f"\nclean_df: {clean_df.shape}  ->  feat_df: {feat_df.shape}")
    print(f"New feature columns ({len(new_cols)}): {new_cols}")

    # build_features must keep every row (row selection belongs in data_cleaning)
    assert len(feat_df) == len(clean_df), "build_features changed the number of rows"

    if not new_cols:
        print("No features yet - add them in build_features().")
        return feat_df

    feats = feat_df[new_cols]
    print("\n-- Summary --")
    print(feats.describe().T.to_string())

    print("\n-- Problems --")
    numeric = feats.select_dtypes("number")
    problems = pd.DataFrame({
        "nan": feats.isna().sum(),
        "inf": np.isinf(numeric).sum().reindex(feats.columns, fill_value=0),
    })
    problems = problems[problems.sum(axis=1) > 0]
    print(problems.to_string() if len(problems) else "No NaN or inf values in the new columns.")

    print("\n-- Sample rows --")
    show = ["quote_date", "option_type", "underlying_last", "strike", "dte", "mid"] + new_cols
    print(feat_df[show].sample(5, random_state=0).to_string())

    return feat_df


if __name__ == "__main__":
    main()

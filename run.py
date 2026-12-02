from build_database.read_raw import save_parq, read_db
from data_cleaning.data_cleaning import clean_options, save_clean_data
from features.feature_engineering import build_features, TARGET, FEATURES
from model.BSM import bsm_price, summary

def main():
    save_parq()
    tsla_df = read_db("tsla")
    clean_df = clean_options(tsla_df)
    save_clean_data(clean_df, "tsla")
    print('\nclean_df: ', clean_df.shape)

    ## -- Feature engineering (features/feature_engineering.py) ------------
    # Same columns for every model: TARGET (mid_over_S), FEATURES (main no-lag set),
    # LAG_FEATURES (lag experiment only) and CANDIDATE_FEATURES (built, not yet chosen).
    feat_df = build_features(clean_df)
    print('feat_df: ', feat_df.shape)
    print(f'target: {TARGET}  features: {FEATURES}')

    # BSM model using inputs: (underlying_last, strike, T, r, iv, is_call)
    results = clean_df.apply(bsm_price, axis=1)
    clean_df[results.columns] = results
    clean_df['bsm_error'] = clean_df['bsm_price'] - clean_df['mid']

    print(clean_df[['quote_date', 'option_type', 'strike', 'dte', 'mid', 'bsm_price', 'bsm_error']].head(10))
    print(clean_df[['bsm_delta', 'bsm_gamma', 'bsm_vega', 'bsm_theta', 'bsm_rho', 'bsm_charm']].head(10))
    print('MAE:', clean_df['bsm_error'].abs().mean())
    print('RMSE:', (clean_df['bsm_error'] ** 2).mean() ** 0.5)
    # summary 
    summary(clean_df)

    # TODO: binomial pricing on feat_df (inputs: underlying_last, strike, T, r, hist_vol, is_call)

if __name__ == "__main__":
    main()

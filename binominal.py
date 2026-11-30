from build_database.read_raw import save_parq, read_db
from data_cleaning.data_cleaning import clean_options, save_clean_data


def main():
    save_parq()
    tsla_df = read_db("tsla")
    clean_df = clean_options(tsla_df)
    save_clean_data(clean_df, "tsla")
    print('\nclean_df: ', clean_df.shape)

    ## -- Earlier chunk - kept for review ------------------------
    #  # filter data
    # base_mask, call_mask, put_mask,  = filter(tsla_df)
    # base_df = tsla_df.loc[base_mask].copy()
    # print('base_df: ', base_df.shape)

    # '''version 1 dataset if we use all masks'''
    # paired_df = tsla_df.loc[call_mask & put_mask].copy()
    # print('paired_df: ', paired_df.shape)

    # data_test(
    #     paired_df,
    #     features=["underlying_last", "strike", "dte", "moneyness"],
    #     targets=["c_mid", "p_mid"],
    # )

    # '''version 2 separate mask for call and put then combined to one'''
    # call_df = tsla_df[call_mask].copy().assign(is_call=1)
    # put_df = tsla_df[put_mask].copy().assign(is_call=0)

    # combined_df = pd.concat([call_df,put_df], ignore_index=True)

    # print('\ncombined_df: ', combined_df.shape)

    # combined_df["market_mid"] = np.where(
    #     combined_df["is_call"] == 1,
    #     combined_df["c_mid"],
    #     combined_df["p_mid"],
    # )

    # data_test(
    #     combined_df,
    #     features=[
    #         "underlying_last", "strike", "dte",
    #         "moneyness", "is_call",
    #     ],
    #     targets=["market_mid"],
    # )
    ## ----------------------------------------------------------------

    # TODO: feature engineering
    # TODO: binomial pricing on clean_df


if __name__ == "__main__":
    main()

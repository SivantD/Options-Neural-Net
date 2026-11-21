from build_database.read_raw import save_parq, read_db
from data_cleaning.data_cleaning import clean_options


def main():
    save_parq()
    tsla_df = read_db("tsla")
    clean_df = clean_options(tsla_df)
    print('\nclean_df: ', clean_df.shape)

    # TODO: binomial pricing on clean_df


if __name__ == "__main__":
    main()

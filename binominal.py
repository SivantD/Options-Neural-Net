import pandas as pd
import numpy as np

from  build_database.read_raw import save_parq, read_db


def main():
    save_parq()
    tsla_df = read_db("tsla")
    print(tsla_df)

if __name__ == "__main__":
    main()
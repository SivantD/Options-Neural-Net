import duckdb as db
from pathlib import Path

# Repository root (the folder above build_database/), so this works on any machine
root = Path(__file__).resolve().parents[1]

def save_parq():
    with db.connect(str(root/"options_raw.ddb")) as conn:
        for ticker in ['aapl','nvda','qqq','tsla']:
            if not (root/"parquet"/ticker).is_dir():
                print(f"{ticker.upper()}: no parquet folder, skipped")
                continue
            parquet_path = (root/"parquet"/ticker/ "*.parquet").as_posix()

            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {ticker} AS
                SELECT *
                FROM read_parquet('{parquet_path}', union_by_name = true)           
            """)

            rows = conn.execute(f'SELECT COUNT(*) FROM {ticker}').fetchone()[0]
            
            print(f"{ticker.upper()}: {rows:,} rows")

    return 'Saved db successfully.'

def read_db(ticker):
    with db.connect(str(root/"options_raw.ddb"), read_only=True) as conn:
        df = conn.execute(f"""
                SELECT ticker, quote_date, expire_date, underlying_last, strike, dte,
                       c_bid, c_ask, p_bid, p_ask, c_iv, p_iv,
                       c_last, p_last, c_volume, p_volume
                FROM {ticker}               
            """).fetch_df()

        return df
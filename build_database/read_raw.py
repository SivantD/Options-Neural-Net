import duckdb as db
from pathlib import Path

root = Path("D:\\PycharmProjects\\Options-Neural-Net-main")

def save_parq():
    with db.connect(str(root/"options_raw.ddb")) as conn:
        for ticker in ['aapl','nvda','qqq','tsla']:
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
                       c_bid, c_ask, p_bid, p_ask, c_iv, p_iv
                FROM {ticker}               
            """).fetch_df()

        return df
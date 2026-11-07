"""Build one Parquet file per ticker per year from the raw options-EOD .7z archives.

Each archive holds monthly files named like `aapl_eod_202204.txt`. The script groups
those monthly files by (ticker, year), using the YYYYMM in the file name rather than
the archive name, because some archives overlap (e.g. tsla_eod_2021 and tsla_eod_2021q3
both contain July 2021). Then it merges each year's months and writes:

    <output_dir>/<ticker>/<ticker>_<year>.parquet

Usage:
    python build_parquet.py                       # raw_zips/ -> parquet/, all tickers
    python build_parquet.py --tickers aapl nvda   # only some tickers
    python build_parquet.py --overwrite           # rebuild files that already exist

Querying with DuckDB afterwards:
    import duckdb
    con = duckdb.connect()
    df = con.sql('''
        SELECT quote_date, expire_date, strike, c_bid, c_ask, c_iv
        FROM read_parquet('parquet/*/*.parquet', union_by_name = true)
        WHERE ticker = 'AAPL' AND year = 2020 AND dte <= 30
    ''').df()
"""
import argparse
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
import py7zr

# Columns kept as text; every other column (except dates) is made numeric so the
# schema is the same in every file (empty volume columns would otherwise be read
# as different types in different months).
STRING_COLS = {"ticker", "quote_readtime", "c_size", "p_size"}
DATE_COLS = {"quote_date", "expire_date"}

MONTH_FILE_RE = re.compile(r"^([a-z]+)_eod_(\d{4})(\d{2})\.txt$", re.IGNORECASE)


def read_month(path: Path, ticker: str) -> pd.DataFrame:
    """Read one monthly .txt file and put it in a standard format."""
    df = pd.read_csv(path, skipinitialspace=True, low_memory=False)
    df.columns = [c.strip("[] ").lower() for c in df.columns]
    df.insert(0, "ticker", ticker.upper())

    for col in df.columns:
        if col in DATE_COLS:
            df[col] = pd.to_datetime(df[col].astype(str).str.strip())
        elif col in STRING_COLS:
            df[col] = df[col].astype("string").str.strip()
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ------------------------------------------------------------------
    # TODO (per-month cleaning): put cleaning that runs on each monthly file
    # BEFORE the merge here, e.g. dropping bad rows, filtering strikes/DTE,
    # fixing outliers, renaming or dropping columns.
    # ------------------------------------------------------------------

    return df


def build_ticker(ticker: str, archives: list[Path], out_dir: Path, overwrite: bool) -> None:
    ticker_dir = out_dir / ticker
    ticker_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        # 1) Extract every archive for this ticker into its own subfolder so files
        #    with the same name from overlapping archives don't overwrite each other.
        for i, a in enumerate(archives):
            with py7zr.SevenZipFile(a) as z:
                z.extractall(path=Path(tmp) / f"{i:03d}")

        # 2) Collect monthly files, de-duplicate months (keep the largest copy),
        #    and group them by year.
        months: dict[str, Path] = {}
        for p in Path(tmp).rglob("*.txt"):
            if p.stat().st_size == 0 or not MONTH_FILE_RE.match(p.name):
                continue
            key = p.name.lower()
            if key in months:
                print(f"  duplicate month {p.name}: keeping the larger copy")
                if p.stat().st_size <= months[key].stat().st_size:
                    continue
            months[key] = p

        by_year: dict[int, list[Path]] = defaultdict(list)
        for name, p in months.items():
            year = int(MONTH_FILE_RE.match(name).group(2))
            by_year[year].append(p)

        # 3) Merge each year's months and write one Parquet file per year.
        for year in sorted(by_year):
            out_file = ticker_dir / f"{ticker}_{year}.parquet"
            if out_file.exists() and not overwrite:
                print(f"{ticker.upper()} {year}: exists, skipping (use --overwrite)")
                continue

            files = sorted(by_year[year], key=lambda p: p.name)
            df = pd.concat([read_month(p, ticker) for p in files], ignore_index=True)
            df.insert(1, "year", year)

            # ----------------------------------------------------------
            # TODO (per-year cleaning): put cleaning that needs the whole
            # merged year here, e.g. drop duplicate rows across months,
            # sort, compute features that span months.
            # ----------------------------------------------------------
            df = df.sort_values(["quote_date", "expire_date", "strike"], ignore_index=True)

            df.to_parquet(out_file, engine="pyarrow", compression="zstd", index=False)
            size_mb = out_file.stat().st_size / 1e6
            print(f"{ticker.upper()} {year}: {len(files)} months, {len(df):,} rows "
                  f"-> {out_file} ({size_mb:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("raw_zips"),
                        help="folder with the .7z archives (default: raw_zips)")
    parser.add_argument("--output", type=Path, default=Path("parquet"),
                        help="output folder (default: parquet)")
    parser.add_argument("--tickers", nargs="*", help="only build these tickers")
    parser.add_argument("--overwrite", action="store_true",
                        help="rebuild Parquet files that already exist")
    args = parser.parse_args()

    # Group archives by ticker (text before the first "_").
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in sorted(args.input.glob("*.7z")):
        groups[f.name.split("_")[0].lower()].append(f)

    wanted = {t.lower() for t in args.tickers} if args.tickers else set(groups)
    for ticker in sorted(wanted):
        if ticker not in groups:
            print(f"no archives found for {ticker}")
            continue
        build_ticker(ticker, groups[ticker], args.output, args.overwrite)


if __name__ == "__main__":
    main()

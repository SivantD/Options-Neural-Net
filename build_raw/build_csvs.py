"""Combine monthly options-EOD files into one CSV per ticker.

Usage:  python build_csvs.py <folder_with_7z_files> <output_folder>
"""
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
import py7zr

archive_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

# 1) Group the .7z archives by ticker (the text before the first "_")
groups = {}
for f in sorted(archive_dir.glob("*.7z")):
    ticker = re.sub(r"^[0-9a-f]{8}-", "", f.name).split("_")[0].lower()
    groups.setdefault(ticker, []).append(f)

for ticker, archives in groups.items():
    out_csv = out_dir / f"{ticker}_options_eod.csv"
    if out_csv.exists():
        out_csv.unlink()

    with tempfile.TemporaryDirectory() as tmp:
        # 2) Extract every archive for this ticker into a temp folder
        for a in archives:
            with py7zr.SevenZipFile(a) as z:
                z.extract(path=tmp)

        # 3) Read each monthly .txt (skipping empty ones), clean, append
        files = sorted(Path(tmp).rglob("*.txt"), key=lambda p: p.name)
        files = [p for p in files if p.stat().st_size > 0]
        seen_months = set()
        first = True
        n_rows = 0
        for p in files:
            if p.name in seen_months:        # guard against duplicate months
                continue
            seen_months.add(p.name)
            df = pd.read_csv(p, skipinitialspace=True, low_memory=False)
            df.columns = [c.strip("[] ").lower() for c in df.columns]
            df.insert(0, "ticker", ticker.upper())
            df["quote_date"] = pd.to_datetime(df["quote_date"].str.strip())
            df["expire_date"] = pd.to_datetime(df["expire_date"].str.strip())
            df.to_csv(out_csv, mode="a", header=first, index=False)
            first = False
            n_rows += len(df)
    print(f"{ticker.upper()}: {len(seen_months)} months, {n_rows:,} rows -> {out_csv}")
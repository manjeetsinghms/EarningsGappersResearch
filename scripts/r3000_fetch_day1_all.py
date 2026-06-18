"""
Russell 3000 - Fetch Day-1 OHLC for ALL gapper events
======================================================
Fetches next trading day OHLC after each reaction day.
Batches by ticker for efficiency. Caches to CSV.
"""

import os, sys, io, time
import pandas as pd
import numpy as np
import yfinance as yf

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
GAPPER_CSV = os.path.join(OUTPUT_DIR, "r3000_earnings_gappers.csv")
CACHE_CSV = os.path.join(OUTPUT_DIR, "r3000_all_day1.csv")


def fetch_all():
    df = pd.read_csv(GAPPER_CSV)
    print(f"Loaded {len(df):,} events, {df['ticker'].nunique()} tickers")

    # Check for existing cache to resume
    done_keys = set()
    if os.path.exists(CACHE_CSV):
        cached = pd.read_csv(CACHE_CSV)
        print(f"Existing cache: {len(cached):,} events")
        done_keys = set(zip(cached["ticker"], cached["reaction_date"]))
        results = cached.to_dict("records")
    else:
        results = []

    remaining = df[~df.apply(lambda r: (r["ticker"], r["reaction_date"]) in done_keys, axis=1)]
    print(f"Remaining to fetch: {len(remaining):,} events")

    if len(remaining) == 0:
        print("All done!")
        return

    tickers_done = 0
    total_tickers = remaining["ticker"].nunique()
    events_fetched = 0
    errors = 0
    save_interval = 100  # save every N tickers

    for ticker, group in remaining.groupby("ticker"):
        tickers_done += 1
        try:
            reaction_dates = pd.to_datetime(group["reaction_date"])
            start = (reaction_dates.min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            end = (reaction_dates.max() + pd.Timedelta(days=10)).strftime("%Y-%m-%d")

            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                errors += 1
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            for _, row in group.iterrows():
                reaction_date = pd.Timestamp(row["reaction_date"])
                dates = hist.index
                reaction_idx = dates.searchsorted(reaction_date)
                if reaction_idx >= len(dates):
                    continue

                day1_idx = reaction_idx + 1
                rec = {
                    "ticker": row["ticker"],
                    "announcement_date": row["announcement_date"],
                    "reaction_date": row["reaction_date"],
                    "is_am": row["is_am"],
                    "gap_pct": row["gap_pct"],
                    "consensus_eps": row["consensus_eps"],
                    "actual_eps": row["actual_eps"],
                    "day0_open": row["reaction_day_open"],
                    "day0_close": row["reaction_day_close"],
                    "day0_high": row["reaction_day_high"],
                    "day0_low": row["reaction_day_low"],
                    "prev_close": row["prev_close"],
                }

                if day1_idx < len(dates):
                    rec["day1_open"] = hist.iloc[day1_idx]["Open"]
                    rec["day1_close"] = hist.iloc[day1_idx]["Close"]
                    rec["day1_high"] = hist.iloc[day1_idx]["High"]
                    rec["day1_low"] = hist.iloc[day1_idx]["Low"]
                else:
                    rec["day1_open"] = np.nan
                    rec["day1_close"] = np.nan
                    rec["day1_high"] = np.nan
                    rec["day1_low"] = np.nan

                results.append(rec)
                events_fetched += 1

        except Exception as e:
            errors += 1

        if tickers_done % 50 == 0:
            print(f"  [{tickers_done}/{total_tickers}] {events_fetched:,} events fetched, {errors} errors")

        if tickers_done % save_interval == 0:
            out_df = pd.DataFrame(results)
            out_df.to_csv(CACHE_CSV, index=False)
            print(f"  ** Checkpoint saved: {len(out_df):,} events **")

    # Final save
    out_df = pd.DataFrame(results)
    out_df.to_csv(CACHE_CSV, index=False)
    print(f"\nDone! Saved {len(out_df):,} events to {CACHE_CSV}")
    print(f"Errors: {errors}")


if __name__ == "__main__":
    fetch_all()

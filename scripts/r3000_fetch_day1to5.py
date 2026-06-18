"""
Russell 3000 - Fetch Day 1 to Day 5 OHLCV data
================================================
For qualifying bullish gap events (gap >= +5%, positive close Day 0, volume > 2x),
fetches the next 5 trading days of OHLCV data from yfinance.

Day 0 = earnings reaction day (same day AM, next day PM) - already in gapper DB
Day 1 = first day after Day 0
Day 2-5 = subsequent days

Saves to cache: r3000_bullish_day1to5.csv
Use --no-cache to force re-fetch.
"""

import os
import sys
import io
import time
import pandas as pd
import numpy as np
import yfinance as yf

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
GAPPER_CSV = os.path.join(OUTPUT_DIR, "r3000_earnings_gappers.csv")
CACHE_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")


def load_qualifying_events():
    """Load gapper DB and filter for bullish qualifying events."""
    df = pd.read_csv(GAPPER_CSV)
    print(f"Loaded {len(df):,} total events from gapper database")

    # Bullish gap conditions: gap >= +5%, positive close (C>O), volume > 2x
    mask = (
        (df["gap_pct"] >= 5.0)
        & (df["reaction_day_close"] > df["reaction_day_open"])
        & (df["volume_multiple"] > 2.0)
    )
    qualified = df[mask].copy()
    print(f"Qualifying bullish events (gap>=5%, C>O, vol>2x): {len(qualified):,}")
    print(f"  Unique tickers: {qualified['ticker'].nunique()}")
    return qualified


def fetch_day1to5(qualified):
    """Fetch Day 1 through Day 5 OHLCV for all qualifying events."""
    results = []
    tickers_done = 0
    total_tickers = qualified["ticker"].nunique()
    total_events = len(qualified)

    for ticker, group in qualified.groupby("ticker"):
        tickers_done += 1
        try:
            # Get date range for this ticker's events
            reaction_dates = pd.to_datetime(group["reaction_date"])
            start = (reaction_dates.min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            end = (reaction_dates.max() + pd.Timedelta(days=15)).strftime("%Y-%m-%d")

            hist = yf.Ticker(ticker).history(start=start, end=end, interval="1d")
            if hist.empty:
                continue
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)

            for _, row in group.iterrows():
                reaction_date = pd.Timestamp(row["reaction_date"])
                dates = hist.index
                reaction_idx = dates.searchsorted(reaction_date)
                if reaction_idx >= len(dates):
                    continue

                rec = {
                    "ticker": row["ticker"],
                    "announcement_date": row["announcement_date"],
                    "reaction_date": row["reaction_date"],
                    "is_am": row["is_am"],
                    "gap_pct": row["gap_pct"],
                    "volume_multiple": row["volume_multiple"],
                    "consensus_eps": row["consensus_eps"],
                    "actual_eps": row["actual_eps"],
                    "day0_open": row["reaction_day_open"],
                    "day0_close": row["reaction_day_close"],
                    "day0_high": row["reaction_day_high"],
                    "day0_low": row["reaction_day_low"],
                    "day0_volume": row["reaction_day_volume"],
                    "prev_close": row["prev_close"],
                }

                # Fetch Day 1 through Day 5
                for day_offset in range(1, 6):
                    day_idx = reaction_idx + day_offset
                    if day_idx < len(dates):
                        rec[f"day{day_offset}_open"] = hist.iloc[day_idx]["Open"]
                        rec[f"day{day_offset}_close"] = hist.iloc[day_idx]["Close"]
                        rec[f"day{day_offset}_high"] = hist.iloc[day_idx]["High"]
                        rec[f"day{day_offset}_low"] = hist.iloc[day_idx]["Low"]
                        rec[f"day{day_offset}_volume"] = hist.iloc[day_idx]["Volume"]
                    else:
                        rec[f"day{day_offset}_open"] = np.nan
                        rec[f"day{day_offset}_close"] = np.nan
                        rec[f"day{day_offset}_high"] = np.nan
                        rec[f"day{day_offset}_low"] = np.nan
                        rec[f"day{day_offset}_volume"] = np.nan

                results.append(rec)
        except Exception as e:
            print(f"  {ticker}: ERROR - {e}")

        if tickers_done % 50 == 0:
            print(f"  ... {tickers_done}/{total_tickers} tickers done ({len(results)} events collected)")
        time.sleep(0.2)

    return pd.DataFrame(results)


def main():
    print("=" * 70)
    print("  Russell 3000 - Fetch Day 1 to Day 5 OHLCV")
    print("  Bullish qualifying: gap >= +5%, positive close, volume > 2x")
    print("=" * 70)
    print()

    # Check cache
    if os.path.exists(CACHE_CSV) and "--no-cache" not in sys.argv:
        df = pd.read_csv(CACHE_CSV)
        print(f"Loaded cached data: {len(df):,} events from {os.path.basename(CACHE_CSV)}")
        print(f"  Unique tickers: {df['ticker'].nunique()}")
        print(f"  Use --no-cache to force re-fetch")
        return

    qualified = load_qualifying_events()
    if qualified.empty:
        print("No qualifying events found.")
        return

    print(f"\nFetching Day 1-5 OHLCV for {qualified['ticker'].nunique()} tickers...")
    print(f"This will take a while...\n")

    result_df = fetch_day1to5(qualified)
    print(f"\nFetched data for {len(result_df):,} events")

    # Save cache
    result_df.to_csv(CACHE_CSV, index=False)
    print(f"Saved to: {CACHE_CSV}")


if __name__ == "__main__":
    main()

"""
SP500 Earnings Gap-DOWN Breakdown Holdability Study (Short Side)
================================================================
Setup:
- Gap < -3%, negative close day 0, volume > 1.5x
- Day 0 high not touched by day 1 or day 2
- Day 3 or day 4 close below min low of (day 0-2) = "breakdown"

Questions:
1) How many never close above day 0 open in next 5/10 trading days after breakdown?
2) In how many cases is closing price 5 days after breakdown lower than min(D0-D2) lows?

Fetches extended price data via yfinance for breakdown events.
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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output")
CACHE_CSV = os.path.join(OUT, "analysis_sp500", "sp500_breakdown_short_extended_data.csv")


def identify_breakdown_events():
    """Identify SP500 events where D3 or D4 closed below min low of D0-D2."""
    sp500 = pd.read_csv(os.path.join(OUT, "misc", "sp500_earnings_gappers.csv"))
    sp500_keys = set(zip(sp500["ticker"], sp500["announcement_date"]))

    df = pd.read_csv(os.path.join(OUT, "R3000", "r3000_bearish_day1to5.csv"))

    df["key"] = list(zip(df["ticker"], df["announcement_date"]))
    df = df[df["key"].isin(sp500_keys)].copy()
    df.drop(columns=["key"], inplace=True)

    # Apply setup filters
    mask_gap = df["gap_pct"] < -3
    mask_neg_close = df["day0_close"] < df["prev_close"]
    mask_vol = df["volume_multiple"] > 1.5
    mask_high_holds = (df["day1_high"] < df["day0_high"]) & (df["day2_high"] < df["day0_high"])
    mask_d1_close = df["day1_close"] < df["day0_open"]
    mask_d2_close = df["day2_close"] < df["day0_open"]

    qualified = df[mask_gap & mask_neg_close & mask_vol & mask_high_holds & mask_d1_close & mask_d2_close].copy()

    # Min low of D0-D2
    qualified["min_low_d0_d2"] = qualified[["day0_low", "day1_low", "day2_low"]].min(axis=1)

    # Identify breakdown day
    qualified["d3_breakdown"] = qualified["day3_close"] < qualified["min_low_d0_d2"]
    qualified["d4_breakdown"] = qualified["day4_close"] < qualified["min_low_d0_d2"]
    qualified["has_breakdown"] = qualified["d3_breakdown"] | qualified["d4_breakdown"]

    # Breakdown day: prefer day 3 if both qualify
    qualified["breakdown_day"] = np.where(
        qualified["d3_breakdown"], 3,
        np.where(qualified["d4_breakdown"], 4, 0)
    )

    breakdowns = qualified[qualified["has_breakdown"]].copy()
    print(f"Total qualified events: {len(qualified)}")
    print(f"Breakdown events (D3 or D4 close < min low D0-D2): {len(breakdowns)}")
    print(f"  D3 breakdowns: {(breakdowns['breakdown_day'] == 3).sum()}")
    print(f"  D4 breakdowns: {(breakdowns['breakdown_day'] == 4).sum()}")
    return breakdowns


def fetch_extended_data(breakdowns):
    """Fetch extended price data for breakdown events (up to day 20 from reaction date)."""
    results = []
    tickers_done = 0
    total_tickers = breakdowns["ticker"].nunique()

    for ticker, group in breakdowns.groupby("ticker"):
        tickers_done += 1
        try:
            reaction_dates = pd.to_datetime(group["reaction_date"])
            start = (reaction_dates.min() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            end = (reaction_dates.max() + pd.Timedelta(days=35)).strftime("%Y-%m-%d")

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
                    "gap_pct": row["gap_pct"],
                    "volume_multiple": row["volume_multiple"],
                    "day0_open": row["day0_open"],
                    "day0_close": row["day0_close"],
                    "day0_high": row["day0_high"],
                    "day0_low": row["day0_low"],
                    "min_low_d0_d2": row["min_low_d0_d2"],
                    "breakdown_day": row["breakdown_day"],
                }

                # Fetch day 0 through day 20
                for day_offset in range(0, 21):
                    day_idx = reaction_idx + day_offset
                    if day_idx < len(dates):
                        rec[f"day{day_offset}_ext_open"] = hist.iloc[day_idx]["Open"]
                        rec[f"day{day_offset}_ext_close"] = hist.iloc[day_idx]["Close"]
                        rec[f"day{day_offset}_ext_high"] = hist.iloc[day_idx]["High"]
                        rec[f"day{day_offset}_ext_low"] = hist.iloc[day_idx]["Low"]
                    else:
                        rec[f"day{day_offset}_ext_open"] = np.nan
                        rec[f"day{day_offset}_ext_close"] = np.nan
                        rec[f"day{day_offset}_ext_high"] = np.nan
                        rec[f"day{day_offset}_ext_low"] = np.nan

                results.append(rec)
        except Exception as e:
            print(f"  {ticker}: ERROR - {e}")

        if tickers_done % 20 == 0:
            print(f"  ... {tickers_done}/{total_tickers} tickers done ({len(results)} events)")
        time.sleep(0.15)

    return pd.DataFrame(results)


def analyze(df):
    """Run the holdability analysis on extended data."""
    n = len(df)
    print(f"\n{'=' * 70}")
    print(f"BREAKDOWN HOLDABILITY ANALYSIS (SHORT SIDE) — {n} events")
    print(f"{'=' * 70}")

    # Q1: How many never close above day 0 open in next 5/10 trading days after breakdown?
    print(f"\n--- Q1: Never close above Day 0 open after breakdown ---")

    for hold_period, label in [(5, "5 trading days"), (10, "10 trading days")]:
        never_above = 0
        valid_count = 0

        for _, row in df.iterrows():
            bd = int(row["breakdown_day"])
            day0_open = row["day0_open"]
            all_below = True
            has_data = True

            for d in range(bd + 1, bd + hold_period + 1):
                col = f"day{d}_ext_close"
                if col not in df.columns or pd.isna(row.get(col)):
                    has_data = False
                    break
                if row[col] > day0_open:
                    all_below = False
                    break

            if has_data:
                valid_count += 1
                if all_below:
                    never_above += 1

        pct = never_above / valid_count if valid_count > 0 else 0
        print(f"  Next {label} after breakdown:")
        print(f"    Never closed above D0 open: {never_above} / {valid_count} = {pct:.1%}")

    # Including breakdown day itself
    print(f"\n  (Including breakdown day itself in the window:)")
    for hold_period, label in [(5, "5 trading days"), (10, "10 trading days")]:
        never_above = 0
        valid_count = 0

        for _, row in df.iterrows():
            bd = int(row["breakdown_day"])
            day0_open = row["day0_open"]
            all_below = True
            has_data = True

            for d in range(bd, bd + hold_period + 1):
                col = f"day{d}_ext_close"
                if col not in df.columns or pd.isna(row.get(col)):
                    has_data = False
                    break
                if row[col] > day0_open:
                    all_below = False
                    break

            if has_data:
                valid_count += 1
                if all_below:
                    never_above += 1

        pct = never_above / valid_count if valid_count > 0 else 0
        print(f"    {label} (incl. breakdown day): {never_above} / {valid_count} = {pct:.1%}")

    # Q2: Closing price 5/10 days after breakdown lower than min(D0-D2) lows?
    print(f"\n--- Q2: Close 5/10 days after breakdown < min low(D0-D2) ---")

    for days_after, label in [(5, "5 days"), (10, "10 days")]:
        below = 0
        valid_count = 0
        rets = []

        for _, row in df.iterrows():
            bd = int(row["breakdown_day"])
            target_day = bd + days_after
            col = f"day{target_day}_ext_close"
            if col not in df.columns or pd.isna(row.get(col)):
                continue

            valid_count += 1
            close_val = row[col]
            min_low = row["min_low_d0_d2"]
            # Negative return = still below min low (good for shorts)
            ret = (close_val - min_low) / min_low * 100
            rets.append(ret)

            if close_val < min_low:
                below += 1

        pct = below / valid_count if valid_count > 0 else 0
        avg_ret = np.mean(rets) if rets else 0
        med_ret = np.median(rets) if rets else 0
        print(f"  {label} after breakdown:")
        print(f"    Close < min low(D0-D2): {below} / {valid_count} = {pct:.1%}")
        print(f"    Avg return vs min low:    {avg_ret:+.2f}%  (negative = still below)")
        print(f"    Median return vs min low: {med_ret:+.2f}%")

    # Breakdown by D3 vs D4
    print(f"\n--- Breakdown by breakdown day (D3 vs D4) ---")
    for bd_filter, bd_label in [(3, "Day 3 breakdown"), (4, "Day 4 breakdown")]:
        sub = df[df["breakdown_day"] == bd_filter]
        n_sub = len(sub)
        if n_sub == 0:
            continue
        print(f"\n  {bd_label} ({n_sub} events):")

        for hold_period in [5, 10]:
            never_above = 0
            valid_count = 0
            for _, row in sub.iterrows():
                bd = int(row["breakdown_day"])
                day0_open = row["day0_open"]
                all_below = True
                has_data = True
                for d in range(bd + 1, bd + hold_period + 1):
                    col = f"day{d}_ext_close"
                    if col not in df.columns or pd.isna(row.get(col)):
                        has_data = False
                        break
                    if row[col] > day0_open:
                        all_below = False
                        break
                if has_data:
                    valid_count += 1
                    if all_below:
                        never_above += 1
            pct = never_above / valid_count if valid_count > 0 else 0
            print(f"    Never close > D0 open (next {hold_period}d): {never_above}/{valid_count} = {pct:.1%}")

        for days_after in [5, 10]:
            below = 0
            valid_count = 0
            rets = []
            for _, row in sub.iterrows():
                bd = int(row["breakdown_day"])
                target_day = bd + days_after
                col = f"day{target_day}_ext_close"
                if col not in df.columns or pd.isna(row.get(col)):
                    continue
                valid_count += 1
                ret = (row[col] - row["min_low_d0_d2"]) / row["min_low_d0_d2"] * 100
                rets.append(ret)
                if row[col] < row["min_low_d0_d2"]:
                    below += 1
            pct = below / valid_count if valid_count > 0 else 0
            avg_ret = np.mean(rets) if rets else 0
            print(f"    Close < min low after {days_after}d: {below}/{valid_count} = {pct:.1%} (avg ret vs min low: {avg_ret:+.2f}%)")

    # Sample trades
    print(f"\n{'=' * 70}")
    print("SAMPLE BREAKDOWN EVENTS")
    print("=" * 70)
    cols = ["ticker", "announcement_date", "gap_pct", "volume_multiple",
            "day0_open", "min_low_d0_d2", "breakdown_day"]
    for d in [3, 4, 5, 8, 10, 13, 14]:
        c = f"day{d}_ext_close"
        if c in df.columns:
            cols.append(c)
    print(df[cols].to_string(index=False, max_rows=30))


def main():
    print("=" * 70)
    print("  SP500 Breakdown Holdability Study (SHORT SIDE)")
    print("  Gap<-3%, neg close, vol>1.5x, D0 high held, D3/D4 breakdown")
    print("=" * 70)

    if os.path.exists(CACHE_CSV) and "--no-cache" not in sys.argv:
        df = pd.read_csv(CACHE_CSV)
        print(f"\nLoaded cached extended data: {len(df)} events")
        print(f"  Use --no-cache to force re-fetch")
        analyze(df)
        return

    breakdowns = identify_breakdown_events()
    if breakdowns.empty:
        print("No breakdown events found.")
        return

    print(f"\nFetching extended price data for {breakdowns['ticker'].nunique()} tickers...")
    result_df = fetch_extended_data(breakdowns)
    print(f"\nFetched extended data for {len(result_df)} events")

    os.makedirs(os.path.dirname(CACHE_CSV), exist_ok=True)
    result_df.to_csv(CACHE_CSV, index=False)
    print(f"Saved to: {CACHE_CSV}")

    analyze(result_df)


if __name__ == "__main__":
    main()

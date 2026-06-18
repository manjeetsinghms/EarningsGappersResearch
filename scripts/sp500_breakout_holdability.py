"""
SP500 Earnings Gap-Up Breakout Holdability Study
=================================================
Setup:
- Gap > 3%, positive close day 0, volume > 1.5x
- Day 0 low not touched by day 1 or day 2
- Day 3 or day 4 close above max high of (day 0-2) = "breakout"

Questions:
1) How many never close below day 0 open in the next 5/10 trading days after breakout?
2) In how many cases is the closing price 5 days after breakout higher than max(D0-D2) highs?

Fetches extended price data via yfinance for breakout events.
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
CACHE_CSV = os.path.join(OUT, "analysis_sp500", "sp500_breakout_extended_data.csv")


def identify_breakout_events():
    """Identify SP500 events where D3 or D4 closed above max high of D0-D2."""
    # Load SP500 gappers for membership
    sp500 = pd.read_csv(os.path.join(OUT, "misc", "sp500_earnings_gappers.csv"))
    sp500_keys = set(zip(sp500["ticker"], sp500["announcement_date"]))

    # Load R3000 bullish day1-5 data
    df = pd.read_csv(os.path.join(OUT, "R3000", "r3000_bullish_day1to5.csv"))

    # Filter to SP500
    df["key"] = list(zip(df["ticker"], df["announcement_date"]))
    df = df[df["key"].isin(sp500_keys)].copy()
    df.drop(columns=["key"], inplace=True)

    # Apply setup filters
    mask_gap = df["gap_pct"] > 3
    mask_pos_close = df["day0_close"] > df["prev_close"]
    mask_vol = df["volume_multiple"] > 1.5
    mask_low_holds = (df["day1_low"] > df["day0_low"]) & (df["day2_low"] > df["day0_low"])
    mask_d1_close = df["day1_close"] > df["day0_open"]
    mask_d2_close = df["day2_close"] > df["day0_open"]

    qualified = df[mask_gap & mask_pos_close & mask_vol & mask_low_holds & mask_d1_close & mask_d2_close].copy()

    # Max high of D0-D2
    qualified["max_high_d0_d2"] = qualified[["day0_high", "day1_high", "day2_high"]].max(axis=1)

    # Identify breakout day
    qualified["d3_breakout"] = qualified["day3_close"] > qualified["max_high_d0_d2"]
    qualified["d4_breakout"] = qualified["day4_close"] > qualified["max_high_d0_d2"]
    qualified["has_breakout"] = qualified["d3_breakout"] | qualified["d4_breakout"]

    # Breakout day: prefer day 3 if both qualify
    qualified["breakout_day"] = np.where(
        qualified["d3_breakout"], 3,
        np.where(qualified["d4_breakout"], 4, 0)
    )

    breakouts = qualified[qualified["has_breakout"]].copy()
    print(f"Total qualified events: {len(qualified)}")
    print(f"Breakout events (D3 or D4 close > max high D0-D2): {len(breakouts)}")
    print(f"  D3 breakouts: {(breakouts['breakout_day'] == 3).sum()}")
    print(f"  D4 breakouts: {(breakouts['breakout_day'] == 4).sum()}")
    return breakouts


def fetch_extended_data(breakouts):
    """Fetch extended price data for breakout events (up to day 20 from reaction date)."""
    results = []
    tickers_done = 0
    total_tickers = breakouts["ticker"].nunique()

    for ticker, group in breakouts.groupby("ticker"):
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
                    "max_high_d0_d2": row["max_high_d0_d2"],
                    "breakout_day": row["breakout_day"],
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
    print(f"BREAKOUT HOLDABILITY ANALYSIS — {n} events")
    print(f"{'=' * 70}")

    # For each event, breakout happens on breakout_day (3 or 4)
    # "Next 5 trading days" = breakout_day+1 through breakout_day+5
    # "Next 10 trading days" = breakout_day+1 through breakout_day+10

    # Q1: How many never close below day 0 open in next 5/10 trading days after breakout?
    print(f"\n--- Q1: Never close below Day 0 open after breakout ---")

    for hold_period, label in [(5, "5 trading days"), (10, "10 trading days")]:
        never_below = 0
        valid_count = 0

        for _, row in df.iterrows():
            bd = int(row["breakout_day"])
            day0_open = row["day0_open"]
            all_above = True
            has_data = True

            for d in range(bd + 1, bd + hold_period + 1):
                col = f"day{d}_ext_close"
                if col not in df.columns or pd.isna(row.get(col)):
                    has_data = False
                    break
                if row[col] < day0_open:
                    all_above = False
                    break

            if has_data:
                valid_count += 1
                if all_above:
                    never_below += 1

        pct = never_below / valid_count if valid_count > 0 else 0
        print(f"  Next {label} after breakout:")
        print(f"    Never closed below D0 open: {never_below} / {valid_count} = {pct:.1%}")

    # Also: never close below day 0 open from breakout day itself through next N days
    print(f"\n  (Including breakout day itself in the window:)")
    for hold_period, label in [(5, "5 trading days"), (10, "10 trading days")]:
        never_below = 0
        valid_count = 0

        for _, row in df.iterrows():
            bd = int(row["breakout_day"])
            day0_open = row["day0_open"]
            all_above = True
            has_data = True

            for d in range(bd, bd + hold_period + 1):
                col = f"day{d}_ext_close"
                if col not in df.columns or pd.isna(row.get(col)):
                    has_data = False
                    break
                if row[col] < day0_open:
                    all_above = False
                    break

            if has_data:
                valid_count += 1
                if all_above:
                    never_below += 1

        pct = never_below / valid_count if valid_count > 0 else 0
        print(f"    {label} (incl. breakout day): {never_below} / {valid_count} = {pct:.1%}")

    # Q2: Closing price 5 days after breakout higher than max(D0-D2) highs?
    print(f"\n--- Q2: Close 5 days after breakout > max high(D0-D2) ---")

    for days_after, label in [(5, "5 days"), (10, "10 days")]:
        above = 0
        valid_count = 0
        rets = []

        for _, row in df.iterrows():
            bd = int(row["breakout_day"])
            target_day = bd + days_after
            col = f"day{target_day}_ext_close"
            if col not in df.columns or pd.isna(row.get(col)):
                continue

            valid_count += 1
            close_val = row[col]
            max_high = row["max_high_d0_d2"]
            ret = (close_val - max_high) / max_high * 100
            rets.append(ret)

            if close_val > max_high:
                above += 1

        pct = above / valid_count if valid_count > 0 else 0
        avg_ret = np.mean(rets) if rets else 0
        med_ret = np.median(rets) if rets else 0
        print(f"  {label} after breakout:")
        print(f"    Close > max high(D0-D2): {above} / {valid_count} = {pct:.1%}")
        print(f"    Avg return vs max high:  {avg_ret:+.2f}%")
        print(f"    Median return vs max high: {med_ret:+.2f}%")

    # Bonus: breakdown by D3 vs D4 breakout
    print(f"\n--- Breakdown by breakout day (D3 vs D4) ---")
    for bd_filter, bd_label in [(3, "Day 3 breakout"), (4, "Day 4 breakout")]:
        sub = df[df["breakout_day"] == bd_filter]
        n_sub = len(sub)
        if n_sub == 0:
            continue
        print(f"\n  {bd_label} ({n_sub} events):")

        # Q1 for this subset: next 5 and 10
        for hold_period in [5, 10]:
            never_below = 0
            valid_count = 0
            for _, row in sub.iterrows():
                bd = int(row["breakout_day"])
                day0_open = row["day0_open"]
                all_above = True
                has_data = True
                for d in range(bd + 1, bd + hold_period + 1):
                    col = f"day{d}_ext_close"
                    if col not in df.columns or pd.isna(row.get(col)):
                        has_data = False
                        break
                    if row[col] < day0_open:
                        all_above = False
                        break
                if has_data:
                    valid_count += 1
                    if all_above:
                        never_below += 1
            pct = never_below / valid_count if valid_count > 0 else 0
            print(f"    Never close < D0 open (next {hold_period}d): {never_below}/{valid_count} = {pct:.1%}")

        # Q2 for this subset: 5 days after
        for days_after in [5, 10]:
            above = 0
            valid_count = 0
            rets = []
            for _, row in sub.iterrows():
                bd = int(row["breakout_day"])
                target_day = bd + days_after
                col = f"day{target_day}_ext_close"
                if col not in df.columns or pd.isna(row.get(col)):
                    continue
                valid_count += 1
                ret = (row[col] - row["max_high_d0_d2"]) / row["max_high_d0_d2"] * 100
                rets.append(ret)
                if row[col] > row["max_high_d0_d2"]:
                    above += 1
            pct = above / valid_count if valid_count > 0 else 0
            avg_ret = np.mean(rets) if rets else 0
            print(f"    Close > max high after {days_after}d: {above}/{valid_count} = {pct:.1%} (avg ret: {avg_ret:+.2f}%)")

    # Print sample trades
    print(f"\n{'=' * 70}")
    print("SAMPLE BREAKOUT EVENTS")
    print("=" * 70)
    cols = ["ticker", "announcement_date", "gap_pct", "volume_multiple",
            "day0_open", "max_high_d0_d2", "breakout_day"]
    # Add a few extended day closes for context
    for d in [3, 4, 5, 8, 10, 13, 14]:
        c = f"day{d}_ext_close"
        if c in df.columns:
            cols.append(c)
    print(df[cols].to_string(index=False, max_rows=30))


def main():
    print("=" * 70)
    print("  SP500 Breakout Holdability Study")
    print("  Gap>3%, pos close, vol>1.5x, D0 low held, D3/D4 breakout")
    print("=" * 70)

    # Check cache
    if os.path.exists(CACHE_CSV) and "--no-cache" not in sys.argv:
        df = pd.read_csv(CACHE_CSV)
        print(f"\nLoaded cached extended data: {len(df)} events")
        print(f"  Use --no-cache to force re-fetch")
        analyze(df)
        return

    breakouts = identify_breakout_events()
    if breakouts.empty:
        print("No breakout events found.")
        return

    print(f"\nFetching extended price data for {breakouts['ticker'].nunique()} tickers...")
    result_df = fetch_extended_data(breakouts)
    print(f"\nFetched extended data for {len(result_df)} events")

    # Save cache
    os.makedirs(os.path.dirname(CACHE_CSV), exist_ok=True)
    result_df.to_csv(CACHE_CSV, index=False)
    print(f"Saved to: {CACHE_CSV}")

    analyze(result_df)


if __name__ == "__main__":
    main()

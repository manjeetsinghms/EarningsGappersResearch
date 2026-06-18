"""
Russell 3000 - First Close Below 1/2 Day 0 Range Analysis
==========================================================
Setup: Gap >= +5%, positive close Day 0, volume > 2x

Finds the first bar (Day 1-5) that closes below the midpoint of Day 0 range.
Then checks next-day stats: close-to-close and open-to-close.
"""

import os
import sys
import io
import pandas as pd
import numpy as np

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
CACHE_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")


def main():
    df = pd.read_csv(CACHE_CSV)
    df = df.dropna(subset=["day1_open", "day1_close"])
    print(f"Qualifying bullish events (gap>=5%, C>O, vol>2x): {len(df):,}")

    # Midpoint of Day 0 range
    df["day0_mid"] = (df["day0_high"] + df["day0_low"]) / 2

    # Find first bar (Day 1-5) that closes below Day 0 midpoint
    records = []
    for idx, row in df.iterrows():
        mid = row["day0_mid"]
        trigger_day = None
        trigger_close = None

        for d in range(1, 6):
            close_col = f"day{d}_close"
            if pd.isna(row.get(close_col)):
                continue
            if row[close_col] < mid:
                trigger_day = d
                trigger_close = row[close_col]
                break

        if trigger_day is not None:
            # Next day after trigger
            next_d = trigger_day + 1
            next_open_col = f"day{next_d}_open"
            next_close_col = f"day{next_d}_close"

            next_open = row.get(next_open_col)
            next_close = row.get(next_close_col)

            if pd.notna(next_open) and pd.notna(next_close) and pd.notna(trigger_close):
                records.append({
                    "ticker": row["ticker"],
                    "announcement_date": row["announcement_date"],
                    "gap_pct": row["gap_pct"],
                    "volume_multiple": row["volume_multiple"],
                    "day0_mid": mid,
                    "day0_high": row["day0_high"],
                    "day0_low": row["day0_low"],
                    "trigger_day": trigger_day,
                    "trigger_close": trigger_close,
                    "next_open": next_open,
                    "next_close": next_close,
                    # close-to-close: trigger close -> next close
                    "c2c_ret": (next_close - trigger_close) / trigger_close * 100,
                    # open-to-close: next open -> next close
                    "o2c_ret": (next_close - next_open) / next_open * 100,
                })

    results = pd.DataFrame(records)
    print(f"Events where Day 1-5 closed below 1/2 Day 0 range: {len(results):,} ({len(results)/len(df)*100:.1f}%)")
    print(f"Events that NEVER closed below 1/2 Day 0 range: {len(df)-len(results):,} ({(len(df)-len(results))/len(df)*100:.1f}%)")
    print()

    # Q1: Which day triggered?
    print("=" * 70)
    print("Q1: First bar closing below 1/2 Day 0 range")
    print("=" * 70)
    print()
    print("  Distribution of trigger day:")
    for d in range(1, 6):
        count = (results["trigger_day"] == d).sum()
        pct = count / len(results) * 100 if len(results) > 0 else 0
        print(f"    Day {d}: {count:,} ({pct:.1f}%)")

    # Q2: Next day stats
    print()
    print("=" * 70)
    print("Q2: Next day after first close below 1/2 Day 0 range")
    print("=" * 70)

    # Close-to-close
    c2c_winners = (results["c2c_ret"] > 0).sum()
    c2c_wr = c2c_winners / len(results) * 100
    c2c_pf_w = results[results["c2c_ret"] > 0]["c2c_ret"].sum()
    c2c_pf_l = abs(results[results["c2c_ret"] <= 0]["c2c_ret"].sum())
    c2c_pf = c2c_pf_w / c2c_pf_l if c2c_pf_l > 0 else 999

    print()
    print("  --- CLOSE-TO-CLOSE (trigger close -> next day close) ---")
    print(f"  Trades:       {len(results):,}")
    print(f"  Winners:      {c2c_winners:,} ({c2c_wr:.1f}%)")
    print(f"  Avg return:   {results['c2c_ret'].mean():.2f}%")
    print(f"  Median return:{results['c2c_ret'].median():.2f}%")
    print(f"  Avg winner:   {results[results['c2c_ret']>0]['c2c_ret'].mean():.2f}%")
    print(f"  Avg loser:    {results[results['c2c_ret']<=0]['c2c_ret'].mean():.2f}%")
    print(f"  Profit factor:{c2c_pf:.2f}")

    # Open-to-close
    o2c_winners = (results["o2c_ret"] > 0).sum()
    o2c_wr = o2c_winners / len(results) * 100
    o2c_pf_w = results[results["o2c_ret"] > 0]["o2c_ret"].sum()
    o2c_pf_l = abs(results[results["o2c_ret"] <= 0]["o2c_ret"].sum())
    o2c_pf = o2c_pf_w / o2c_pf_l if o2c_pf_l > 0 else 999

    print()
    print("  --- OPEN-TO-CLOSE (next day open -> next day close) ---")
    print(f"  Trades:       {len(results):,}")
    print(f"  Winners:      {o2c_winners:,} ({o2c_wr:.1f}%)")
    print(f"  Avg return:   {results['o2c_ret'].mean():.2f}%")
    print(f"  Median return:{results['o2c_ret'].median():.2f}%")
    print(f"  Avg winner:   {results[results['o2c_ret']>0]['o2c_ret'].mean():.2f}%")
    print(f"  Avg loser:    {results[results['o2c_ret']<=0]['o2c_ret'].mean():.2f}%")
    print(f"  Profit factor:{o2c_pf:.2f}")

    # Breakdown by trigger day
    print()
    print("=" * 70)
    print("BREAKDOWN BY TRIGGER DAY")
    print("=" * 70)
    print()
    print(f"  {'Trigger':<10} {'N':<8} {'C2C WR':<10} {'C2C Avg':<10} {'C2C PF':<8} {'O2C WR':<10} {'O2C Avg':<10} {'O2C PF':<8}")
    print(f"  {'-'*74}")

    for d in range(1, 6):
        sub = results[results["trigger_day"] == d]
        if len(sub) == 0:
            continue
        c_wr = (sub["c2c_ret"] > 0).mean() * 100
        c_avg = sub["c2c_ret"].mean()
        c_pw = sub[sub["c2c_ret"] > 0]["c2c_ret"].sum()
        c_pl = abs(sub[sub["c2c_ret"] <= 0]["c2c_ret"].sum())
        c_pf = c_pw / c_pl if c_pl > 0 else 999

        o_wr = (sub["o2c_ret"] > 0).mean() * 100
        o_avg = sub["o2c_ret"].mean()
        o_pw = sub[sub["o2c_ret"] > 0]["o2c_ret"].sum()
        o_pl = abs(sub[sub["o2c_ret"] <= 0]["o2c_ret"].sum())
        o_pf = o_pw / o_pl if o_pl > 0 else 999

        print(f"  Day {d:<5} {len(sub):<8,} {c_wr:<10.1f}% {c_avg:<10.2f}% {c_pf:<8.2f} {o_wr:<10.1f}% {o_avg:<10.2f}% {o_pf:<8.2f}")

    # Are these longs or shorts? (buying the dip or shorting the breakdown?)
    # The user asked for "win rate" - likely interested in shorting (continuation down)
    # Let's show both perspectives
    print()
    print("=" * 70)
    print("PERSPECTIVE: Is this a SHORT signal or a BUY-THE-DIP signal?")
    print("=" * 70)
    print()
    print("  SHORT perspective (next day close < trigger close):")
    short_wr = (results["c2c_ret"] < 0).mean() * 100
    short_avg = -results["c2c_ret"].mean()
    print(f"    Win Rate: {short_wr:.1f}% | Avg Return: {short_avg:+.2f}%")
    print()
    print("  LONG perspective (next day close > trigger close):")
    print(f"    Win Rate: {c2c_wr:.1f}% | Avg Return: {results['c2c_ret'].mean():+.2f}%")


if __name__ == "__main__":
    main()

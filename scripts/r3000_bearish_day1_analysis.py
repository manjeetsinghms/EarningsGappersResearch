"""
Russell 3000 - Bearish Gap Day 1 Follow-Through Analysis
=========================================================
Qualifying: gap <= -5%, negative close Day 0 (C<O), volume > 2x

Q1: How many Day 1 closed below Day 0 lows?
Q2: Does Day 0 close position matter? (bottom 1/3 = near low = strong selling)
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
CACHE_CSV = os.path.join(OUTPUT_DIR, "r3000_bearish_day1to5.csv")


def main():
    df = pd.read_csv(CACHE_CSV)
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])
    print(f"Qualifying bearish events (gap<=-5%, C<O, vol>2x): {len(df):,}")

    # Day 0 range position (for bearish: bottom 1/3 = close near low = strong selling)
    d0_range = df["day0_high"] - df["day0_low"]
    df["day0_range_pos"] = (df["day0_close"] - df["day0_low"]) / d0_range.replace(0, np.nan)

    # Day 1 winner for shorts = Day 1 close < Day 0 low
    df["day1_below_day0_low"] = df["day1_close"] < df["day0_low"]
    # Also track Day 1 return (short perspective: open - close) / open
    df["day1_short_ret"] = (df["day1_open"] - df["day1_close"]) / df["day1_open"] * 100

    # Range thirds (for bearish, bottom = strong, top = weak selling)
    df["day0_range_third"] = pd.cut(
        df["day0_range_pos"],
        bins=[-0.001, 0.333, 0.667, 1.001],
        labels=["Bottom 1/3", "Middle 1/3", "Top 1/3"],
        include_lowest=True,
    )

    winners = df[df["day1_below_day0_low"]]
    losers = df[~df["day1_below_day0_low"]]

    print()
    print("=" * 70)
    print("Q1: How many Day 1 closed below Day 0 lows?")
    print("    (Short winner = Day 1 Close < Day 0 Low)")
    print("=" * 70)
    wr = len(winners) / len(df) * 100
    print(f"  Total events:                 {len(df):,}")
    print(f"  Day 1 Close < Day 0 Low:      {len(winners):,} ({wr:.1f}%)")
    print(f"  Day 1 Close >= Day 0 Low:     {len(losers):,} ({100-wr:.1f}%)")
    print(f"  Avg Day 1 short ret (all):    {df['day1_short_ret'].mean():.2f}%")
    print(f"  Avg Day 1 short ret (winners):{winners['day1_short_ret'].mean():.2f}%")
    print(f"  Avg Day 1 short ret (losers): {losers['day1_short_ret'].mean():.2f}%")

    print()
    print("=" * 70)
    print("Q2: Does Day 0 close position matter for Day 1 short winners?")
    print("    Bottom 1/3 = close near Day 0 low (strong selling)")
    print("    Top 1/3 = close near Day 0 high (weak selling, long wick down)")
    print("=" * 70)

    print(f"\n  ALL qualifying events by Day 0 close position:")
    print(f"    {'Range Third':<15} {'Count':<10} {'D1<D0Low':<12} {'Win Rate':<10} {'Avg Short Ret'}")
    print(f"    {'-'*60}")

    for third in ["Bottom 1/3", "Middle 1/3", "Top 1/3"]:
        subset = df[df["day0_range_third"] == third]
        if len(subset) == 0:
            continue
        sub_w = subset["day1_below_day0_low"].sum()
        sub_wr = sub_w / len(subset) * 100
        sub_ret = subset["day1_short_ret"].mean()
        print(f"    {third:<15} {len(subset):<10,} {sub_w:<12,} {sub_wr:<10.1f}% {sub_ret:.2f}%")

    # Distribution of Day 0 close position among winners
    print(f"\n  Day 1 short winners - distribution of Day 0 close position:")
    for third in ["Bottom 1/3", "Middle 1/3", "Top 1/3"]:
        subset = winners[winners["day0_range_third"] == third]
        pct = len(subset) / len(winners) * 100 if len(winners) > 0 else 0
        print(f"    {third:<15} {len(subset):,} ({pct:.1f}%)")

    print(f"\n  Avg Day 0 range position (0=at low, 1=at high):")
    print(f"    All events:      {df['day0_range_pos'].mean():.3f}")
    print(f"    Day 1 winners:   {winners['day0_range_pos'].mean():.3f}")
    print(f"    Day 1 losers:    {losers['day0_range_pos'].mean():.3f}")

    # Additional: gap size breakdown
    print()
    print("=" * 70)
    print("BREAKDOWN BY GAP SIZE")
    print("=" * 70)
    gap_bins = [-100, -20, -15, -10, -7, -5]
    gap_labels = ["20%+", "15-20%", "10-15%", "7-10%", "5-7%"]
    df["gap_bucket"] = pd.cut(df["gap_pct"].abs(), bins=[5, 7, 10, 15, 20, 100], labels=["5-7%", "7-10%", "10-15%", "15-20%", "20%+"], include_lowest=True)

    print(f"\n    {'Gap':<10} {'Count':<10} {'D1<D0Low':<12} {'Win Rate':<10} {'Avg Short Ret'}")
    print(f"    {'-'*55}")
    for bucket in ["5-7%", "7-10%", "10-15%", "15-20%", "20%+"]:
        sub = df[df["gap_bucket"] == bucket]
        if len(sub) == 0:
            continue
        sw = sub["day1_below_day0_low"].sum()
        swr = sw / len(sub) * 100
        sr = sub["day1_short_ret"].mean()
        print(f"    {bucket:<10} {len(sub):<10,} {sw:<12,} {swr:<10.1f}% {sr:.2f}%")

    # Volume breakdown
    print()
    print("=" * 70)
    print("BREAKDOWN BY VOLUME MULTIPLE")
    print("=" * 70)
    vol_bins = [2, 3, 4, 5, 7, 100]
    vol_labels = ["2-3x", "3-4x", "4-5x", "5-7x", "7x+"]
    df["vol_bucket"] = pd.cut(df["volume_multiple"], bins=vol_bins, labels=vol_labels, include_lowest=True)

    print(f"\n    {'Vol':<10} {'Count':<10} {'D1<D0Low':<12} {'Win Rate':<10} {'Avg Short Ret'}")
    print(f"    {'-'*55}")
    for bucket in vol_labels:
        sub = df[df["vol_bucket"] == bucket]
        if len(sub) == 0:
            continue
        sw = sub["day1_below_day0_low"].sum()
        swr = sw / len(sub) * 100
        sr = sub["day1_short_ret"].mean()
        print(f"    {bucket:<10} {len(sub):<10,} {sw:<12,} {swr:<10.1f}% {sr:.2f}%")

    # Hold period
    print()
    print("=" * 70)
    print("HOLD PERIOD (short from Day 1 open)")
    print("=" * 70)
    for label, col in [("Day1 Close", "day1_close"), ("Day2 Close", "day2_close"), ("Day3 Close", "day3_close"), ("Day5 Close", "day5_close")]:
        sub = df.dropna(subset=[col])
        ret = (sub["day1_open"] - sub[col]) / sub["day1_open"] * 100
        wr_h = (ret > 0).mean() * 100
        pf_w = ret[ret > 0].sum()
        pf_l = abs(ret[ret <= 0].sum())
        pf_h = pf_w / pf_l if pf_l > 0 else 999
        print(f"  {label:<12} Trades: {len(sub):,} | WR: {wr_h:.1f}% | Avg Ret: {ret.mean():.2f}% | PF: {pf_h:.2f}")

    # Best combo: bottom 1/3 close position
    print()
    print("=" * 70)
    print("BEST SETUP: Day 0 close in Bottom 1/3 (near low)")
    print("=" * 70)
    bot = df[df["day0_range_third"] == "Bottom 1/3"]
    if len(bot) > 0:
        for label, col in [("Day1 Close", "day1_close"), ("Day2 Close", "day2_close"), ("Day3 Close", "day3_close"), ("Day5 Close", "day5_close")]:
            sub = bot.dropna(subset=[col])
            ret = (sub["day1_open"] - sub[col]) / sub["day1_open"] * 100
            wr_h = (ret > 0).mean() * 100
            pf_w = ret[ret > 0].sum()
            pf_l = abs(ret[ret <= 0].sum())
            pf_h = pf_w / pf_l if pf_l > 0 else 999
            print(f"  {label:<12} Trades: {len(sub):,} | WR: {wr_h:.1f}% | Avg Ret: {ret.mean():.2f}% | PF: {pf_h:.2f}")


if __name__ == "__main__":
    main()

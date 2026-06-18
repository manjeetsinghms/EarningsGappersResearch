"""
Russell 3000 - Bullish Gap Day 1 Follow-Through Analysis
=========================================================
Qualifying conditions:
  - Gap >= +5% on Day 0
  - Positive close on Day 0 (Close > Open)
  - Volume on Day 0 > 2x average volume

Questions:
1) How many Day 1 closed above Day 0 highs?
2) Of those, where did Day 0 close within its range (top 1/3, middle, bottom)?
3) Of those, are Day 1 winners a function of gap%?
4) Of those, are Day 1 winners a function of Day 0 range as multiple of price?

Goal: find conditions that explain Day 1 winners (Day 1 close > Day 0 high).
"""

import os
import sys
import io
import pandas as pd
import numpy as np

# Fix Windows console encoding
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")
CACHE_CSV = os.path.join(OUTPUT_DIR, "r3000_bullish_day1to5.csv")


def load_data():
    if not os.path.exists(CACHE_CSV):
        print(f"ERROR: Cache not found: {CACHE_CSV}")
        print("Run r3000_fetch_day1to5.py first.")
        sys.exit(1)
    df = pd.read_csv(CACHE_CSV)
    print(f"Loaded {len(df):,} qualifying bullish events")
    print(f"  Conditions: gap >= +5%, Close > Open on Day 0, Volume > 2x avg")
    # Drop rows missing Day 1 data
    df = df.dropna(subset=["day1_open", "day1_close", "day1_high", "day1_low"])
    print(f"  Events with valid Day 1 data: {len(df):,}")
    return df


def day0_range_position(row):
    """Where Day 0 closed within its range. Returns 0-1 (0=low, 1=high)."""
    d0_range = row["day0_high"] - row["day0_low"]
    if d0_range == 0:
        return 0.5
    return (row["day0_close"] - row["day0_low"]) / d0_range


def day0_range_pct(row):
    """Day 0 range as a percentage of opening price."""
    if row["day0_open"] == 0:
        return 0
    return (row["day0_high"] - row["day0_low"]) / row["day0_open"] * 100


def main():
    print("=" * 70)
    print("  Bullish Gap - Day 1 Follow-Through Analysis")
    print("  Qualifying: gap >= +5%, positive close Day 0, volume > 2x")
    print("  Day 1 Winner = Day 1 Close > Day 0 High")
    print("=" * 70)

    df = load_data()

    # Compute key metrics
    df["day0_range_pos"] = df.apply(day0_range_position, axis=1)
    df["day0_range_pct"] = df.apply(day0_range_pct, axis=1)
    df["day1_closed_above_day0_high"] = df["day1_close"] > df["day0_high"]
    df["day1_return"] = (df["day1_close"] - df["day1_open"]) / df["day1_open"] * 100
    df["day0_range_third"] = pd.cut(
        df["day0_range_pos"],
        bins=[-0.001, 0.333, 0.667, 1.001],
        labels=["Bottom 1/3", "Middle 1/3", "Top 1/3"],
        include_lowest=True
    )

    lines = []
    lines.append("Bullish Gap - Day 1 Follow-Through Analysis")
    lines.append("=" * 70)
    lines.append(f"Qualifying: gap >= +5%, positive close Day 0, volume > 2x")
    lines.append(f"Total qualifying events: {len(df):,}")
    lines.append(f"Day 1 Winner defined as: Day 1 Close > Day 0 High")
    lines.append("")

    # ===== Q1: How many Day 1 closed above Day 0 highs? =====
    lines.append("-" * 70)
    lines.append("Q1: How many Day 1 closed above Day 0 highs?")
    lines.append("-" * 70)

    winners = df[df["day1_closed_above_day0_high"]]
    losers = df[~df["day1_closed_above_day0_high"]]
    wr = len(winners) / len(df) * 100

    lines.append(f"  Total events:                  {len(df):,}")
    lines.append(f"  Day 1 Close > Day 0 High:      {len(winners):,} ({wr:.1f}%)")
    lines.append(f"  Day 1 Close <= Day 0 High:     {len(losers):,} ({100-wr:.1f}%)")
    lines.append(f"  Avg Day 1 return (all):        {df['day1_return'].mean():.2f}%")
    lines.append(f"  Avg Day 1 return (winners):    {winners['day1_return'].mean():.2f}%")
    lines.append(f"  Avg Day 1 return (losers):     {losers['day1_return'].mean():.2f}%")

    # ===== Q2: Day 0 close position within range =====
    lines.append("")
    lines.append("-" * 70)
    lines.append("Q2: Where did Day 0 close within its range for Day 1 winners?")
    lines.append("    (0 = at low, 1 = at high; thirds: bottom <0.33, mid 0.33-0.67, top >0.67)")
    lines.append("-" * 70)

    lines.append(f"\n  ALL qualifying events by Day 0 close position:")
    lines.append(f"    {'Range Third':<15} {'Count':<10} {'Day1 Winners':<15} {'Win Rate':<12} {'Avg Day1 Ret'}")
    lines.append(f"    {'-'*65}")

    for third in ["Bottom 1/3", "Middle 1/3", "Top 1/3"]:
        subset = df[df["day0_range_third"] == third]
        if len(subset) == 0:
            continue
        sub_winners = subset["day1_closed_above_day0_high"].sum()
        sub_wr = sub_winners / len(subset) * 100
        sub_ret = subset["day1_return"].mean()
        lines.append(f"    {third:<15} {len(subset):<10,} {sub_winners:<15,} {sub_wr:<12.1f}% {sub_ret:.2f}%")

    # For Day 1 winners specifically
    lines.append(f"\n  Day 1 winners (close > Day 0 high) - distribution of Day 0 close position:")
    for third in ["Bottom 1/3", "Middle 1/3", "Top 1/3"]:
        subset = winners[winners["day0_range_third"] == third]
        pct = len(subset) / len(winners) * 100 if len(winners) > 0 else 0
        lines.append(f"    {third:<15} {len(subset):,} ({pct:.1f}%)")

    lines.append(f"\n  Avg Day 0 range position (0=low, 1=high):")
    lines.append(f"    All events:   {df['day0_range_pos'].mean():.3f}")
    lines.append(f"    Day 1 winners:{winners['day0_range_pos'].mean():.3f}")
    lines.append(f"    Day 1 losers: {losers['day0_range_pos'].mean():.3f}")

    # ===== Q3: Are winners a function of gap%? =====
    lines.append("")
    lines.append("-" * 70)
    lines.append("Q3: Are Day 1 winners a function of gap%?")
    lines.append("-" * 70)

    gap_bins = [5, 7, 10, 15, 20, 100]
    gap_labels = ["5-7%", "7-10%", "10-15%", "15-20%", "20%+"]
    df["gap_bucket"] = pd.cut(df["gap_pct"], bins=gap_bins, labels=gap_labels, include_lowest=True)

    lines.append(f"\n    {'Gap Bucket':<12} {'Count':<10} {'Day1 Winners':<15} {'Win Rate':<12} {'Avg Day1 Ret'}")
    lines.append(f"    {'-'*65}")

    for bucket in gap_labels:
        subset = df[df["gap_bucket"] == bucket]
        if len(subset) == 0:
            continue
        sub_winners = subset["day1_closed_above_day0_high"].sum()
        sub_wr = sub_winners / len(subset) * 100
        sub_ret = subset["day1_return"].mean()
        lines.append(f"    {bucket:<12} {len(subset):<10,} {sub_winners:<15,} {sub_wr:<12.1f}% {sub_ret:.2f}%")

    lines.append(f"\n  Avg gap% for Day 1 winners: {winners['gap_pct'].mean():.1f}%")
    lines.append(f"  Avg gap% for Day 1 losers:  {losers['gap_pct'].mean():.1f}%")

    # ===== Q4: Are winners a function of Day 0 range as multiple of price? =====
    lines.append("")
    lines.append("-" * 70)
    lines.append("Q4: Are Day 1 winners a function of Day 0 range (as % of price)?")
    lines.append("-" * 70)

    range_bins = [0, 3, 5, 7, 10, 100]
    range_labels = ["0-3%", "3-5%", "5-7%", "7-10%", "10%+"]
    df["range_bucket"] = pd.cut(df["day0_range_pct"], bins=range_bins, labels=range_labels, include_lowest=True)

    lines.append(f"\n    {'Range Bucket':<14} {'Count':<10} {'Day1 Winners':<15} {'Win Rate':<12} {'Avg Day1 Ret'}")
    lines.append(f"    {'-'*65}")

    for bucket in range_labels:
        subset = df[df["range_bucket"] == bucket]
        if len(subset) == 0:
            continue
        sub_winners = subset["day1_closed_above_day0_high"].sum()
        sub_wr = sub_winners / len(subset) * 100
        sub_ret = subset["day1_return"].mean()
        lines.append(f"    {bucket:<14} {len(subset):<10,} {sub_winners:<15,} {sub_wr:<12.1f}% {sub_ret:.2f}%")

    lines.append(f"\n  Avg Day 0 range% for Day 1 winners: {winners['day0_range_pct'].mean():.2f}%")
    lines.append(f"  Avg Day 0 range% for Day 1 losers:  {losers['day0_range_pct'].mean():.2f}%")

    # ===== COMBINED FACTOR ANALYSIS =====
    lines.append("")
    lines.append("-" * 70)
    lines.append("COMBINED FACTORS: Finding conditions that explain Day 1 winners")
    lines.append("-" * 70)

    # Best combos: top 1/3 close position + various gap buckets
    lines.append(f"\n  A) Day 0 close in Top 1/3 of range + gap buckets:")
    lines.append(f"    {'Gap Bucket':<12} {'Count':<10} {'Day1 Winners':<15} {'Win Rate':<12}")
    lines.append(f"    {'-'*50}")
    top_third = df[df["day0_range_third"] == "Top 1/3"]
    for bucket in gap_labels:
        subset = top_third[top_third["gap_bucket"] == bucket]
        if len(subset) == 0:
            continue
        sub_winners = subset["day1_closed_above_day0_high"].sum()
        sub_wr = sub_winners / len(subset) * 100
        lines.append(f"    {bucket:<12} {len(subset):<10,} {sub_winners:<15,} {sub_wr:<12.1f}%")

    # Volume buckets
    lines.append(f"\n  B) Volume multiple buckets (all events):")
    vol_bins = [2, 3, 4, 5, 7, 100]
    vol_labels = ["2-3x", "3-4x", "4-5x", "5-7x", "7x+"]
    df["vol_bucket"] = pd.cut(df["volume_multiple"], bins=vol_bins, labels=vol_labels, include_lowest=True)

    lines.append(f"    {'Vol Bucket':<12} {'Count':<10} {'Day1 Winners':<15} {'Win Rate':<12} {'Avg Day1 Ret'}")
    lines.append(f"    {'-'*65}")
    for bucket in vol_labels:
        subset = df[df["vol_bucket"] == bucket]
        if len(subset) == 0:
            continue
        sub_winners = subset["day1_closed_above_day0_high"].sum()
        sub_wr = sub_winners / len(subset) * 100
        sub_ret = subset["day1_return"].mean()
        lines.append(f"    {bucket:<12} {len(subset):<10,} {sub_winners:<15,} {sub_wr:<12.1f}% {sub_ret:.2f}%")

    # Top combo: top 1/3 + tight range + high volume
    lines.append(f"\n  C) Best combo: Top 1/3 close + range < 5% of price:")
    best = df[(df["day0_range_third"] == "Top 1/3") & (df["day0_range_pct"] < 5)]
    if len(best) > 0:
        best_win = best["day1_closed_above_day0_high"].sum()
        best_wr = best_win / len(best) * 100
        lines.append(f"    Count: {len(best):,} | Winners: {best_win:,} | Win Rate: {best_wr:.1f}%")
        lines.append(f"    Avg Day 1 Return: {best['day1_return'].mean():.2f}%")

    lines.append(f"\n  D) Best combo: Top 1/3 close + range < 5% + volume > 3x:")
    best2 = df[(df["day0_range_third"] == "Top 1/3") & (df["day0_range_pct"] < 5) & (df["volume_multiple"] > 3)]
    if len(best2) > 0:
        best2_win = best2["day1_closed_above_day0_high"].sum()
        best2_wr = best2_win / len(best2) * 100
        lines.append(f"    Count: {len(best2):,} | Winners: {best2_win:,} | Win Rate: {best2_wr:.1f}%")
        lines.append(f"    Avg Day 1 Return: {best2['day1_return'].mean():.2f}%")

    # EPS factor
    lines.append(f"\n  E) EPS Beat vs Miss factor:")
    eps_valid = df.dropna(subset=["actual_eps", "consensus_eps"])
    eps_beat = eps_valid[eps_valid["actual_eps"] > eps_valid["consensus_eps"]]
    eps_miss = eps_valid[eps_valid["actual_eps"] < eps_valid["consensus_eps"]]

    if len(eps_beat) > 0:
        beat_wr = eps_beat["day1_closed_above_day0_high"].sum() / len(eps_beat) * 100
        lines.append(f"    EPS Beat: {len(eps_beat):,} events | Day1 WR: {beat_wr:.1f}% | Avg Ret: {eps_beat['day1_return'].mean():.2f}%")
    if len(eps_miss) > 0:
        miss_wr = eps_miss["day1_closed_above_day0_high"].sum() / len(eps_miss) * 100
        lines.append(f"    EPS Miss: {len(eps_miss):,} events | Day1 WR: {miss_wr:.1f}% | Avg Ret: {eps_miss['day1_return'].mean():.2f}%")

    # AM vs PM
    lines.append(f"\n  F) AM vs PM:")
    am = df[df["is_am"] == True]
    pm = df[df["is_am"] == False]
    if len(am) > 0:
        am_wr = am["day1_closed_above_day0_high"].sum() / len(am) * 100
        lines.append(f"    AM (same-day): {len(am):,} events | Day1 WR: {am_wr:.1f}% | Avg Ret: {am['day1_return'].mean():.2f}%")
    if len(pm) > 0:
        pm_wr = pm["day1_closed_above_day0_high"].sum() / len(pm) * 100
        lines.append(f"    PM (next-day): {len(pm):,} events | Day1 WR: {pm_wr:.1f}% | Avg Ret: {pm['day1_return'].mean():.2f}%")

    # Print and save
    output = "\n".join(lines)
    print("\n" + output)

    outfile = os.path.join(OUTPUT_DIR, "r3000_bullish_day1_analysis.txt")
    with open(outfile, "w") as f:
        f.write(output)
    print(f"\n\nResults saved to: {outfile}")


if __name__ == "__main__":
    main()

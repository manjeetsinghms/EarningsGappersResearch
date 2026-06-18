"""
SP500 Earnings Gap-Up: Day 0-4 Follow-Through Analysis

Criteria:
- Gap > 3%
- Day 0 close positive (close > open... actually close > prev_close for "positive close")
- Volume > 1.5x average
- Day 0 low NOT touched by day 1 or day 2 (day1_low > day0_low AND day2_low > day0_low)
- Day 1 close > day 0 open
- Day 2 close > day 0 open

Questions:
1) Probability that day 3 or day 4 close > max high of (day0, day1, day2)
2) What if day 2 close is in top 20% of day 0's range?
"""

import pandas as pd
import numpy as np
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "output")

# Load SP500 gappers (for ticker+date pairs to identify SP500 membership)
sp500 = pd.read_csv(os.path.join(OUT, "misc", "sp500_earnings_gappers.csv"))
sp500_keys = set(zip(sp500["ticker"], sp500["announcement_date"]))
print(f"SP500 earnings events: {len(sp500_keys)}")

# Load R3000 bullish day1-5 data (has day0-day5 OHLCV)
df = pd.read_csv(os.path.join(OUT, "R3000", "r3000_bullish_day1to5.csv"))
print(f"R3000 bullish day1to5 rows: {len(df)}")

# Filter to SP500 only
df["key"] = list(zip(df["ticker"], df["announcement_date"]))
df = df[df["key"].isin(sp500_keys)].copy()
df.drop(columns=["key"], inplace=True)
print(f"SP500 bullish rows (after join): {len(df)}")

# ---- Apply filters ----

# Gap > 3%
mask_gap = df["gap_pct"] > 3
print(f"  Gap > 3%: {mask_gap.sum()}")

# Positive close on day 0: day0_close > prev_close
mask_pos_close = df["day0_close"] > df["prev_close"]
print(f"  Day 0 positive close: {mask_pos_close.sum()}")

# Volume > 1.5x average
mask_vol = df["volume_multiple"] > 1.5
print(f"  Volume > 1.5x: {mask_vol.sum()}")

# Day 0 low not touched by day 1 or day 2
mask_d1_holds = df["day1_low"] > df["day0_low"]
mask_d2_holds = df["day2_low"] > df["day0_low"]
mask_low_holds = mask_d1_holds & mask_d2_holds
print(f"  Day0 low not touched by D1/D2: {mask_low_holds.sum()}")

# Day 1 close above day 0 open
mask_d1_close = df["day1_close"] > df["day0_open"]
print(f"  Day 1 close > Day 0 open: {mask_d1_close.sum()}")

# Day 2 close above day 0 open
mask_d2_close = df["day2_close"] > df["day0_open"]
print(f"  Day 2 close > Day 0 open: {mask_d2_close.sum()}")

# Combine all filters
mask_all = mask_gap & mask_pos_close & mask_vol & mask_low_holds & mask_d1_close & mask_d2_close
qualified = df[mask_all].copy()
print(f"\n=== QUALIFIED EVENTS: {len(qualified)} ===\n")

if len(qualified) == 0:
    print("No qualifying events found. Try relaxing filters.")
    exit()

# ---- Analysis ----

# Max high of day 0-2
qualified["max_high_d0_d2"] = qualified[["day0_high", "day1_high", "day2_high"]].max(axis=1)

# Day 0 range
qualified["day0_range"] = qualified["day0_high"] - qualified["day0_low"]

# Day 2 close position in day 0's range (percentile)
qualified["d2_close_in_d0_range"] = (qualified["day2_close"] - qualified["day0_low"]) / qualified["day0_range"]

# Question 1: Probability that day 3 OR day 4 close > max high of (day0-day2)
qualified["d3_close_above"] = qualified["day3_close"] > qualified["max_high_d0_d2"]
qualified["d4_close_above"] = qualified["day4_close"] > qualified["max_high_d0_d2"]
qualified["d3_or_d4_above"] = qualified["d3_close_above"] | qualified["d4_close_above"]

print("=" * 60)
print("QUESTION 1: Probability Day 3 or Day 4 close > max high(D0-D2)")
print("=" * 60)
n = len(qualified)
n_d3 = qualified["d3_close_above"].sum()
n_d4 = qualified["d4_close_above"].sum()
n_either = qualified["d3_or_d4_above"].sum()

print(f"  Total qualified events:       {n}")
print(f"  Day 3 close above:            {n_d3} / {n} = {n_d3/n:.1%}")
print(f"  Day 4 close above:            {n_d4} / {n} = {n_d4/n:.1%}")
print(f"  Day 3 OR Day 4 close above:   {n_either} / {n} = {n_either/n:.1%}")

# Also show average returns
qualified["d3_ret_vs_max"] = (qualified["day3_close"] - qualified["max_high_d0_d2"]) / qualified["max_high_d0_d2"] * 100
qualified["d4_ret_vs_max"] = (qualified["day4_close"] - qualified["max_high_d0_d2"]) / qualified["max_high_d0_d2"] * 100

# Intraday high breach (needed for bucketed analysis below)
qualified["d3_high_above"] = qualified["day3_high"] > qualified["max_high_d0_d2"]
qualified["d4_high_above"] = qualified["day4_high"] > qualified["max_high_d0_d2"]
qualified["d3_or_d4_high_above"] = qualified["d3_high_above"] | qualified["d4_high_above"]
print(f"\n  Avg Day 3 close vs max high(D0-D2): {qualified['d3_ret_vs_max'].mean():+.2f}%")
print(f"  Avg Day 4 close vs max high(D0-D2): {qualified['d4_ret_vs_max'].mean():+.2f}%")

# Question 2: Day 2 close in top 20% of Day 0's range
print(f"\n{'=' * 60}")
print("QUESTION 2: Filter - Day 2 close in TOP 20% of Day 0's range")
print("=" * 60)

# Top 20% means d2_close_in_d0_range >= 0.80
mask_top20 = qualified["d2_close_in_d0_range"] >= 0.80
q2 = qualified[mask_top20].copy()
n2 = len(q2)

print(f"  Events with D2 close in top 20% of D0 range: {n2} / {n}")

if n2 > 0:
    n2_d3 = q2["d3_close_above"].sum()
    n2_d4 = q2["d4_close_above"].sum()
    n2_either = q2["d3_or_d4_above"].sum()

    print(f"  Day 3 close above max high(D0-D2):  {n2_d3} / {n2} = {n2_d3/n2:.1%}")
    print(f"  Day 4 close above max high(D0-D2):  {n2_d4} / {n2} = {n2_d4/n2:.1%}")
    print(f"  Day 3 OR Day 4 close above:         {n2_either} / {n2} = {n2_either/n2:.1%}")
    print(f"\n  Avg Day 3 close vs max high(D0-D2): {q2['d3_ret_vs_max'].mean():+.2f}%")
    print(f"  Avg Day 4 close vs max high(D0-D2): {q2['d4_ret_vs_max'].mean():+.2f}%")
else:
    print("  No events match this additional filter.")

# ---- Bucketed Analysis: Breakout probability by D2 close position in D0 range ----
print(f"\n{'=' * 70}")
print("BREAKOUT PROBABILITY BY DAY 2 CLOSE POSITION IN DAY 0 RANGE")
print("=" * 70)
print("(D2 close position = where D2 close sits relative to D0 low-high range)")
print("(Values >1.0 mean D2 closed above D0 high; <0 means below D0 low)\n")

# Define buckets
buckets = [
    ("Below D0 range (< 0%)",      -999, 0.00),
    ("0% - 20% of D0 range",       0.00, 0.20),
    ("20% - 40% of D0 range",      0.20, 0.40),
    ("40% - 60% of D0 range",      0.40, 0.60),
    ("60% - 80% of D0 range",      0.60, 0.80),
    ("80% - 100% of D0 range",     0.80, 1.00),
    ("Above D0 range (> 100%)",    1.00, 999),
]

header = f"{'Bucket':<30} {'N':>5} {'D3 Close':>12} {'D4 Close':>12} {'D3 or D4':>12} {'D3/D4 High':>12} {'Avg D3 ret':>10} {'Avg D4 ret':>10}"
print(header)
print("-" * len(header))

for label, lo, hi in buckets:
    mask = (qualified["d2_close_in_d0_range"] >= lo) & (qualified["d2_close_in_d0_range"] < hi)
    sub = qualified[mask]
    n_sub = len(sub)
    if n_sub == 0:
        print(f"{label:<30} {n_sub:>5}{'--':>12}{'--':>12}{'--':>12}{'--':>12}{'--':>10}{'--':>10}")
        continue
    d3 = sub["d3_close_above"].sum()
    d4 = sub["d4_close_above"].sum()
    either = sub["d3_or_d4_above"].sum()
    high_either = (sub["d3_high_above"] | sub["d4_high_above"]).sum()
    avg_d3 = sub["d3_ret_vs_max"].mean()
    avg_d4 = sub["d4_ret_vs_max"].mean()
    print(f"{label:<30} {n_sub:>5} {d3:>4}/{n_sub:<3} {d3/n_sub:>4.0%}"
          f"  {d4:>4}/{n_sub:<3} {d4/n_sub:>4.0%}"
          f"  {either:>4}/{n_sub:<3} {either/n_sub:>4.0%}"
          f"  {high_either:>4}/{n_sub:<3} {high_either/n_sub:>4.0%}"
          f"  {avg_d3:>+8.2f}%  {avg_d4:>+8.2f}%")

# Also do a finer quintile-based cut
print(f"\n{'=' * 70}")
print("BREAKOUT PROBABILITY BY D2 CLOSE QUINTILE (equal-count buckets)")
print("=" * 70)

qualified["d2_quintile"] = pd.qcut(qualified["d2_close_in_d0_range"], 5, labels=False, duplicates="drop")
quintile_edges = pd.qcut(qualified["d2_close_in_d0_range"], 5, duplicates="drop").cat.categories

print(f"\n{'Quintile':<35} {'N':>5} {'D3 Close':>12} {'D4 Close':>12} {'D3 or D4':>12} {'D3/D4 High':>12} {'Avg D3 ret':>10} {'Avg D4 ret':>10}")
print("-" * 120)

for i, interval in enumerate(quintile_edges):
    sub = qualified[qualified["d2_quintile"] == i]
    n_sub = len(sub)
    if n_sub == 0:
        continue
    d3 = sub["d3_close_above"].sum()
    d4 = sub["d4_close_above"].sum()
    either = sub["d3_or_d4_above"].sum()
    high_either = (sub["d3_high_above"] | sub["d4_high_above"]).sum()
    avg_d3 = sub["d3_ret_vs_max"].mean()
    avg_d4 = sub["d4_ret_vs_max"].mean()
    label = f"Q{i+1}: {interval}"
    print(f"{label:<35} {n_sub:>5} {d3:>4}/{n_sub:<3} {d3/n_sub:>4.0%}"
          f"  {d4:>4}/{n_sub:<3} {d4/n_sub:>4.0%}"
          f"  {either:>4}/{n_sub:<3} {either/n_sub:>4.0%}"
          f"  {high_either:>4}/{n_sub:<3} {high_either/n_sub:>4.0%}"
          f"  {avg_d3:>+8.2f}%  {avg_d4:>+8.2f}%")

# Print some sample trades
print(f"\n{'=' * 60}")
print("SAMPLE QUALIFIED TRADES")
print("=" * 60)
cols = ["ticker", "announcement_date", "gap_pct", "volume_multiple",
        "day0_open", "day0_close", "day0_high", "day0_low",
        "day1_close", "day2_close", "max_high_d0_d2",
        "day3_close", "day4_close", "d3_or_d4_above", "d2_close_in_d0_range"]
print(qualified[cols].to_string(index=False, max_rows=20))

# Additional stats
print(f"\n{'=' * 60}")
print("ADDITIONAL STATISTICS")
print("=" * 60)
print(f"  Avg gap:             {qualified['gap_pct'].mean():.1f}%")
print(f"  Avg volume multiple: {qualified['volume_multiple'].mean():.1f}x")
print(f"  Avg D2 close in D0 range: {qualified['d2_close_in_d0_range'].mean():.1%}")
print(f"  Median D2 close in D0 range: {qualified['d2_close_in_d0_range'].median():.1%}")

print(f"\n  Day 3 or Day 4 HIGH above max high(D0-D2): {qualified['d3_or_d4_high_above'].sum()} / {n} = {qualified['d3_or_d4_high_above'].sum()/n:.1%}")
print(f"    (intraday breach, not just close)")

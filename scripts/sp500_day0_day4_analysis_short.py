"""
SP500 Earnings Gap-DOWN: Day 0-4 Breakdown Analysis (Short Side)

Criteria:
- Gap < -3%
- Day 0 negative close (close < prev_close)
- Volume > 1.5x average
- Day 0 high NOT touched by day 1 or day 2 (day1_high < day0_high AND day2_high < day0_high)
- Day 1 close < day 0 open
- Day 2 close < day 0 open

Questions:
1) Probability that day 3 or day 4 close below min low of (day0, day1, day2)
2) Bucketed breakdown by where day 2 close sits in day 0's range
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

# Load R3000 bearish day1-5 data (has day0-day5 OHLCV)
df = pd.read_csv(os.path.join(OUT, "R3000", "r3000_bearish_day1to5.csv"))
print(f"R3000 bearish day1to5 rows: {len(df)}")

# Filter to SP500 only
df["key"] = list(zip(df["ticker"], df["announcement_date"]))
df = df[df["key"].isin(sp500_keys)].copy()
df.drop(columns=["key"], inplace=True)
print(f"SP500 bearish rows (after join): {len(df)}")

# ---- Apply filters ----

# Gap < -3%
mask_gap = df["gap_pct"] < -3
print(f"  Gap < -3%: {mask_gap.sum()}")

# Negative close on day 0: day0_close < prev_close
mask_neg_close = df["day0_close"] < df["prev_close"]
print(f"  Day 0 negative close: {mask_neg_close.sum()}")

# Volume > 1.5x average
mask_vol = df["volume_multiple"] > 1.5
print(f"  Volume > 1.5x: {mask_vol.sum()}")

# Day 0 high not touched by day 1 or day 2
mask_d1_holds = df["day1_high"] < df["day0_high"]
mask_d2_holds = df["day2_high"] < df["day0_high"]
mask_high_holds = mask_d1_holds & mask_d2_holds
print(f"  Day0 high not touched by D1/D2: {mask_high_holds.sum()}")

# Day 1 close below day 0 open
mask_d1_close = df["day1_close"] < df["day0_open"]
print(f"  Day 1 close < Day 0 open: {mask_d1_close.sum()}")

# Day 2 close below day 0 open
mask_d2_close = df["day2_close"] < df["day0_open"]
print(f"  Day 2 close < Day 0 open: {mask_d2_close.sum()}")

# Combine all filters
mask_all = mask_gap & mask_neg_close & mask_vol & mask_high_holds & mask_d1_close & mask_d2_close
qualified = df[mask_all].copy()
print(f"\n=== QUALIFIED EVENTS: {len(qualified)} ===\n")

if len(qualified) == 0:
    print("No qualifying events found. Try relaxing filters.")
    exit()

# ---- Analysis ----

# Min low of day 0-2
qualified["min_low_d0_d2"] = qualified[["day0_low", "day1_low", "day2_low"]].min(axis=1)

# Day 0 range
qualified["day0_range"] = qualified["day0_high"] - qualified["day0_low"]

# Day 2 close position in day 0's range (1.0 = at high, 0.0 = at low)
# For short side, "weak" D2 close = near bottom of D0 range
qualified["d2_close_in_d0_range"] = (qualified["day2_close"] - qualified["day0_low"]) / qualified["day0_range"]

# Breakdown (close below) check
qualified["d3_close_below"] = qualified["day3_close"] < qualified["min_low_d0_d2"]
qualified["d4_close_below"] = qualified["day4_close"] < qualified["min_low_d0_d2"]
qualified["d3_or_d4_below"] = qualified["d3_close_below"] | qualified["d4_close_below"]

# Return vs min low
qualified["d3_ret_vs_min"] = (qualified["day3_close"] - qualified["min_low_d0_d2"]) / qualified["min_low_d0_d2"] * 100
qualified["d4_ret_vs_min"] = (qualified["day4_close"] - qualified["min_low_d0_d2"]) / qualified["min_low_d0_d2"] * 100

# Intraday low breach
qualified["d3_low_below"] = qualified["day3_low"] < qualified["min_low_d0_d2"]
qualified["d4_low_below"] = qualified["day4_low"] < qualified["min_low_d0_d2"]
qualified["d3_or_d4_low_below"] = qualified["d3_low_below"] | qualified["d4_low_below"]

print("=" * 60)
print("QUESTION 1: Probability Day 3 or Day 4 close < min low(D0-D2)")
print("=" * 60)
n = len(qualified)
n_d3 = qualified["d3_close_below"].sum()
n_d4 = qualified["d4_close_below"].sum()
n_either = qualified["d3_or_d4_below"].sum()

print(f"  Total qualified events:       {n}")
print(f"  Day 3 close below:            {n_d3} / {n} = {n_d3/n:.1%}")
print(f"  Day 4 close below:            {n_d4} / {n} = {n_d4/n:.1%}")
print(f"  Day 3 OR Day 4 close below:   {n_either} / {n} = {n_either/n:.1%}")

print(f"\n  Avg Day 3 close vs min low(D0-D2): {qualified['d3_ret_vs_min'].mean():+.2f}%")
print(f"  Avg Day 4 close vs min low(D0-D2): {qualified['d4_ret_vs_min'].mean():+.2f}%")
print(f"\n  Day 3 or Day 4 LOW below min low(D0-D2): {qualified['d3_or_d4_low_below'].sum()} / {n} = {qualified['d3_or_d4_low_below'].sum()/n:.1%}")
print(f"    (intraday breach, not just close)")

# ---- Bucketed Analysis: Breakout probability by D2 close position in D0 range ----
print(f"\n{'=' * 70}")
print("BREAKDOWN PROBABILITY BY DAY 2 CLOSE POSITION IN DAY 0 RANGE")
print("=" * 70)
print("(D2 close position = where D2 close sits relative to D0 low-high range)")
print("(For shorts: lower D2 close = stronger bearish continuation)")
print("(Values <0 mean D2 closed below D0 low; >1.0 means above D0 high)\n")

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

header = f"{'Bucket':<30} {'N':>5} {'D3 Close':>12} {'D4 Close':>12} {'D3 or D4':>12} {'D3/D4 Low':>12} {'Avg D3 ret':>10} {'Avg D4 ret':>10}"
print(header)
print("-" * len(header))

for label, lo, hi in buckets:
    mask = (qualified["d2_close_in_d0_range"] >= lo) & (qualified["d2_close_in_d0_range"] < hi)
    sub = qualified[mask]
    n_sub = len(sub)
    if n_sub == 0:
        print(f"{label:<30} {n_sub:>5}{'--':>12}{'--':>12}{'--':>12}{'--':>12}{'--':>10}{'--':>10}")
        continue
    d3 = sub["d3_close_below"].sum()
    d4 = sub["d4_close_below"].sum()
    either = sub["d3_or_d4_below"].sum()
    low_either = (sub["d3_low_below"] | sub["d4_low_below"]).sum()
    avg_d3 = sub["d3_ret_vs_min"].mean()
    avg_d4 = sub["d4_ret_vs_min"].mean()
    print(f"{label:<30} {n_sub:>5} {d3:>4}/{n_sub:<3} {d3/n_sub:>4.0%}"
          f"  {d4:>4}/{n_sub:<3} {d4/n_sub:>4.0%}"
          f"  {either:>4}/{n_sub:<3} {either/n_sub:>4.0%}"
          f"  {low_either:>4}/{n_sub:<3} {low_either/n_sub:>4.0%}"
          f"  {avg_d3:>+8.2f}%  {avg_d4:>+8.2f}%")

# Quintile-based cut
print(f"\n{'=' * 70}")
print("BREAKDOWN PROBABILITY BY D2 CLOSE QUINTILE (equal-count buckets)")
print("=" * 70)

qualified["d2_quintile"] = pd.qcut(qualified["d2_close_in_d0_range"], 5, labels=False, duplicates="drop")
quintile_edges = pd.qcut(qualified["d2_close_in_d0_range"], 5, duplicates="drop").cat.categories

print(f"\n{'Quintile':<35} {'N':>5} {'D3 Close':>12} {'D4 Close':>12} {'D3 or D4':>12} {'D3/D4 Low':>12} {'Avg D3 ret':>10} {'Avg D4 ret':>10}")
print("-" * 120)

for i, interval in enumerate(quintile_edges):
    sub = qualified[qualified["d2_quintile"] == i]
    n_sub = len(sub)
    if n_sub == 0:
        continue
    d3 = sub["d3_close_below"].sum()
    d4 = sub["d4_close_below"].sum()
    either = sub["d3_or_d4_below"].sum()
    low_either = (sub["d3_low_below"] | sub["d4_low_below"]).sum()
    avg_d3 = sub["d3_ret_vs_min"].mean()
    avg_d4 = sub["d4_ret_vs_min"].mean()
    label = f"Q{i+1}: {interval}"
    print(f"{label:<35} {n_sub:>5} {d3:>4}/{n_sub:<3} {d3/n_sub:>4.0%}"
          f"  {d4:>4}/{n_sub:<3} {d4/n_sub:>4.0%}"
          f"  {either:>4}/{n_sub:<3} {either/n_sub:>4.0%}"
          f"  {low_either:>4}/{n_sub:<3} {low_either/n_sub:>4.0%}"
          f"  {avg_d3:>+8.2f}%  {avg_d4:>+8.2f}%")

# Print some sample trades
print(f"\n{'=' * 60}")
print("SAMPLE QUALIFIED TRADES")
print("=" * 60)
cols = ["ticker", "announcement_date", "gap_pct", "volume_multiple",
        "day0_open", "day0_close", "day0_high", "day0_low",
        "day1_close", "day2_close", "min_low_d0_d2",
        "day3_close", "day4_close", "d3_or_d4_below", "d2_close_in_d0_range"]
print(qualified[cols].to_string(index=False, max_rows=20))

# Additional stats
print(f"\n{'=' * 60}")
print("ADDITIONAL STATISTICS")
print("=" * 60)
print(f"  Avg gap:             {qualified['gap_pct'].mean():.1f}%")
print(f"  Avg volume multiple: {qualified['volume_multiple'].mean():.1f}x")
print(f"  Avg D2 close in D0 range: {qualified['d2_close_in_d0_range'].mean():.1%}")
print(f"  Median D2 close in D0 range: {qualified['d2_close_in_d0_range'].median():.1%}")

"""
Russell 3000: Consolidation + D2 Close Position Filter
=======================================================
Same consolidation criteria as before PLUS:
  Bullish: D2 closes in top 20% of D0 range
  Bearish: D2 closes in bottom 20% of D0 range

Compare filtered vs unfiltered consolidation breakout rates.
"""

import os, sys, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BULLISH_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_bullish_day1to5.csv")
BEARISH_CSV = os.path.join(PROJECT_DIR, "output", "R3000", "r3000_bearish_day1to5.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "R3000")


def analyze_bullish():
    df = pd.read_csv(BULLISH_CSV)
    needed = ["day0_open", "day0_close", "day0_high", "day0_low",
              "day1_open", "day1_close", "day1_high", "day1_low",
              "day2_open", "day2_close", "day2_high", "day2_low",
              "day3_open", "day3_close", "day3_high", "day3_low",
              "day4_open", "day4_close", "day4_high", "day4_low"]
    df = df.dropna(subset=needed)
    df = df[df["day0_close"] > df["day0_open"]].copy()
    print(f"Bullish base: {len(df):,} events (gap>=5%, C>O, vol>2x)")

    df["day0_range"] = df["day0_high"] - df["day0_low"]

    # Base consolidation
    df["consol"] = (
        (df["day1_low"] >= df["day0_low"]) &
        (df["day2_low"] >= df["day0_low"]) &
        (df["day1_close"] >= df["day0_open"]) &
        (df["day2_close"] >= df["day0_open"])
    )

    # D2 close position in D0 range
    df["d2_in_d0_range_pct"] = (df["day2_close"] - df["day0_low"]) / df["day0_range"]

    consol = df[df["consol"]].copy()
    print(f"Consolidation: {len(consol):,} ({len(consol)/len(df)*100:.1f}%)")

    # Top 20% of D0 range
    consol_top20 = consol[consol["d2_in_d0_range_pct"] >= 0.80].copy()
    consol_rest = consol[consol["d2_in_d0_range_pct"] < 0.80].copy()
    print(f"  D2 close in top 20% of D0 range: {len(consol_top20):,} ({len(consol_top20)/len(consol)*100:.1f}%)")
    print(f"  D2 close below 80% of D0 range:  {len(consol_rest):,} ({len(consol_rest)/len(consol)*100:.1f}%)")

    # Compute breakout metrics for each group
    def compute_metrics(g, label):
        g = g.copy()
        g["max_high_d0d2"] = g[["day0_high", "day1_high", "day2_high"]].max(axis=1)
        g["d3_breaks"] = g["day3_high"] > g["max_high_d0d2"]
        g["d3_bull"] = g["day3_close"] > g["day3_open"]
        g["d3_brk_bull"] = g["d3_breaks"] & g["d3_bull"]
        g["d3_brk_hold"] = g["d3_breaks"] & (g["day3_close"] > g["max_high_d0d2"])
        g["d3_oc"] = (g["day3_close"] - g["day3_open"]) / g["day3_open"] * 100
        g["d3_holds_low"] = g["day3_low"] >= g["day0_low"]

        g["max_high_d0d3"] = g[["max_high_d0d2", "day3_high"]].max(axis=1)
        g["d4_breaks"] = g["day4_high"] > g["max_high_d0d3"]
        g["d4_bull"] = g["day4_close"] > g["day4_open"]
        g["d4_brk_bull"] = g["d4_breaks"] & g["d4_bull"]
        g["d4_brk_hold"] = g["d4_breaks"] & (g["day4_close"] > g["max_high_d0d3"])
        g["d4_oc"] = (g["day4_close"] - g["day4_open"]) / g["day4_open"] * 100
        g["d4_holds_low"] = g["day4_low"] >= g["day0_low"]

        # By D3 or D4 (either day)
        g["d3_or_d4_breaks"] = g["d3_breaks"] | g["d4_breaks"]
        g["d3_or_d4_brk_bull"] = g["d3_brk_bull"] | g["d4_brk_bull"]

        print(f"\n  --- {label} (n={len(g):,}) ---")
        print(f"  {'Metric':<40} {'Day 3':>10} {'Day 4':>10} {'D3 or D4':>10}")
        print(f"  {'-'*75}")
        print(f"  {'Breaks above max high':40} {g['d3_breaks'].mean()*100:>9.1f}% {g['d4_breaks'].mean()*100:>9.1f}% {g['d3_or_d4_breaks'].mean()*100:>9.1f}%")
        print(f"  {'Breaks + closes bullish (C>O)':40} {g['d3_brk_bull'].mean()*100:>9.1f}% {g['d4_brk_bull'].mean()*100:>9.1f}% {g['d3_or_d4_brk_bull'].mean()*100:>9.1f}%")
        print(f"  {'Breaks + closes above max':40} {g['d3_brk_hold'].mean()*100:>9.1f}% {g['d4_brk_hold'].mean()*100:>9.1f}%")
        print(f"  {'Mean O->C return':40} {g['d3_oc'].mean():>+9.3f}% {g['d4_oc'].mean():>+9.3f}%")
        print(f"  {'Median O->C return':40} {g['d3_oc'].median():>+9.3f}% {g['d4_oc'].median():>+9.3f}%")
        print(f"  {'D0 low holds':40} {g['d3_holds_low'].mean()*100:>9.1f}% {g['d4_holds_low'].mean()*100:>9.1f}%")
        print(f"  {'Win % (O->C > 0)':40} {(g['d3_oc']>0).mean()*100:>9.1f}% {(g['d4_oc']>0).mean()*100:>9.1f}%")

        return g

    print(f"\n{'='*80}")
    print("BULLISH CONSOLIDATION: D2 Close Position Filter")
    print(f"{'='*80}")

    top20 = compute_metrics(consol_top20, "D2 in TOP 20% of D0 range")
    rest = compute_metrics(consol_rest, "D2 BELOW 80% of D0 range")
    all_c = compute_metrics(consol, "ALL consolidation (no D2 filter)")

    # Finer D2 close buckets
    d2_bins = [0, 0.40, 0.60, 0.80, 0.90, 1.0, 999]
    d2_labels = ["0-40%", "40-60%", "60-80%", "80-90%", "90-100%", ">100%"]
    consol["d2_bin"] = pd.cut(consol["d2_in_d0_range_pct"], bins=d2_bins, labels=d2_labels)

    consol["max_high_d0d2"] = consol[["day0_high", "day1_high", "day2_high"]].max(axis=1)
    consol["d3_breaks"] = consol["day3_high"] > consol["max_high_d0d2"]
    consol["d3_bull"] = consol["day3_close"] > consol["day3_open"]
    consol["d3_brk_bull"] = consol["d3_breaks"] & consol["d3_bull"]
    consol["d3_brk_hold"] = consol["d3_breaks"] & (consol["day3_close"] > consol["max_high_d0d2"])
    consol["d3_oc"] = (consol["day3_close"] - consol["day3_open"]) / consol["day3_open"] * 100

    print(f"\n  --- D3 breakout by D2 close position in D0 range ---")
    print(f"  {'D2 Close Bin':<12} {'N':>7} {'D3 Brk%':>8} {'D3 B+Bull':>10} {'D3 B+Hold':>10} {'D3 OC%':>8} {'Win%':>7}")
    print(f"  {'-'*70}")
    for label in d2_labels:
        g = consol[consol["d2_bin"] == label]
        if len(g) < 10:
            continue
        print(f"  {label:<12} {len(g):>7,} {g['d3_breaks'].mean()*100:>7.1f}% "
              f"{g['d3_brk_bull'].mean()*100:>9.1f}% {g['d3_brk_hold'].mean()*100:>9.1f}% "
              f"{g['d3_oc'].mean():>+7.3f}% {(g['d3_oc']>0).mean()*100:>6.1f}%")

    # By gap size for top 20%
    gap_bins = [5, 7, 10, 15, 200]
    gap_labels = ["5-7%", "7-10%", "10-15%", ">15%"]
    consol_top20["gap_bin"] = pd.cut(consol_top20["gap_pct"], bins=gap_bins, labels=gap_labels)

    print(f"\n  --- TOP 20% D2 close: by gap size ---")
    top20_m = consol_top20.copy()
    top20_m["max_high_d0d2"] = top20_m[["day0_high", "day1_high", "day2_high"]].max(axis=1)
    top20_m["d3_breaks"] = top20_m["day3_high"] > top20_m["max_high_d0d2"]
    top20_m["d3_brk_bull"] = top20_m["d3_breaks"] & (top20_m["day3_close"] > top20_m["day3_open"])
    top20_m["d3_oc"] = (top20_m["day3_close"] - top20_m["day3_open"]) / top20_m["day3_open"] * 100

    print(f"  {'Gap':<8} {'N':>6} {'D3 Brk%':>8} {'D3 B+Bull':>10} {'D3 OC%':>8} {'Win%':>7}")
    print(f"  {'-'*50}")
    for label in gap_labels:
        g = top20_m[top20_m["gap_bin"] == label]
        if len(g) < 10:
            continue
        print(f"  {label:<8} {len(g):>6,} {g['d3_breaks'].mean()*100:>7.1f}% "
              f"{g['d3_brk_bull'].mean()*100:>9.1f}% {g['d3_oc'].mean():>+7.3f}% "
              f"{(g['d3_oc']>0).mean()*100:>6.1f}%")

    return consol, consol_top20, consol_rest


def analyze_bearish():
    df = pd.read_csv(BEARISH_CSV)
    needed = ["day0_open", "day0_close", "day0_high", "day0_low",
              "day1_open", "day1_close", "day1_high", "day1_low",
              "day2_open", "day2_close", "day2_high", "day2_low",
              "day3_open", "day3_close", "day3_high", "day3_low",
              "day4_open", "day4_close", "day4_high", "day4_low"]
    df = df.dropna(subset=needed)
    df = df[df["day0_close"] < df["day0_open"]].copy()
    if "volume_multiple" in df.columns:
        df = df[df["volume_multiple"] > 2.0].copy()
    print(f"\nBearish base: {len(df):,} events (gap<=-5%, C<O, vol>2x)")

    df["day0_range"] = df["day0_high"] - df["day0_low"]

    df["consol"] = (
        (df["day1_high"] <= df["day0_high"]) &
        (df["day2_high"] <= df["day0_high"]) &
        (df["day1_close"] <= df["day0_open"]) &
        (df["day2_close"] <= df["day0_open"])
    )

    # D2 close position in D0 range
    df["d2_in_d0_range_pct"] = (df["day2_close"] - df["day0_low"]) / df["day0_range"]

    consol = df[df["consol"]].copy()
    print(f"Consolidation: {len(consol):,} ({len(consol)/len(df)*100:.1f}%)")

    # Bottom 20% of D0 range
    consol_bot20 = consol[consol["d2_in_d0_range_pct"] <= 0.20].copy()
    consol_rest = consol[consol["d2_in_d0_range_pct"] > 0.20].copy()
    print(f"  D2 close in bottom 20% of D0 range: {len(consol_bot20):,} ({len(consol_bot20)/len(consol)*100:.1f}%)")
    print(f"  D2 close above 20% of D0 range:     {len(consol_rest):,} ({len(consol_rest)/len(consol)*100:.1f}%)")

    def compute_metrics(g, label):
        g = g.copy()
        g["min_low_d0d2"] = g[["day0_low", "day1_low", "day2_low"]].min(axis=1)
        g["d3_breaks"] = g["day3_low"] < g["min_low_d0d2"]
        g["d3_bear"] = g["day3_close"] < g["day3_open"]
        g["d3_brk_bear"] = g["d3_breaks"] & g["d3_bear"]
        g["d3_brk_hold"] = g["d3_breaks"] & (g["day3_close"] < g["min_low_d0d2"])
        g["d3_oc"] = (g["day3_close"] - g["day3_open"]) / g["day3_open"] * 100
        g["d3_holds_high"] = g["day3_high"] <= g["day0_high"]

        g["min_low_d0d3"] = g[["min_low_d0d2", "day3_low"]].min(axis=1)
        g["d4_breaks"] = g["day4_low"] < g["min_low_d0d3"]
        g["d4_bear"] = g["day4_close"] < g["day4_open"]
        g["d4_brk_bear"] = g["d4_breaks"] & g["d4_bear"]
        g["d4_brk_hold"] = g["d4_breaks"] & (g["day4_close"] < g["min_low_d0d3"])
        g["d4_oc"] = (g["day4_close"] - g["day4_open"]) / g["day4_open"] * 100
        g["d4_holds_high"] = g["day4_high"] <= g["day0_high"]

        g["d3_or_d4_breaks"] = g["d3_breaks"] | g["d4_breaks"]
        g["d3_or_d4_brk_bear"] = g["d3_brk_bear"] | g["d4_brk_bear"]

        print(f"\n  --- {label} (n={len(g):,}) ---")
        print(f"  {'Metric':<40} {'Day 3':>10} {'Day 4':>10} {'D3 or D4':>10}")
        print(f"  {'-'*75}")
        print(f"  {'Breaks below min low':40} {g['d3_breaks'].mean()*100:>9.1f}% {g['d4_breaks'].mean()*100:>9.1f}% {g['d3_or_d4_breaks'].mean()*100:>9.1f}%")
        print(f"  {'Breaks + closes bearish (C<O)':40} {g['d3_brk_bear'].mean()*100:>9.1f}% {g['d4_brk_bear'].mean()*100:>9.1f}% {g['d3_or_d4_brk_bear'].mean()*100:>9.1f}%")
        print(f"  {'Breaks + closes below min':40} {g['d3_brk_hold'].mean()*100:>9.1f}% {g['d4_brk_hold'].mean()*100:>9.1f}%")
        print(f"  {'Mean O->C return':40} {g['d3_oc'].mean():>+9.3f}% {g['d4_oc'].mean():>+9.3f}%")
        print(f"  {'Median O->C return':40} {g['d3_oc'].median():>+9.3f}% {g['d4_oc'].median():>+9.3f}%")
        print(f"  {'D0 high holds':40} {g['d3_holds_high'].mean()*100:>9.1f}% {g['d4_holds_high'].mean()*100:>9.1f}%")
        print(f"  {'Bear win % (O->C < 0)':40} {(g['d3_oc']<0).mean()*100:>9.1f}% {(g['d4_oc']<0).mean()*100:>9.1f}%")

        return g

    print(f"\n{'='*80}")
    print("BEARISH CONSOLIDATION: D2 Close Position Filter")
    print(f"{'='*80}")

    bot20 = compute_metrics(consol_bot20, "D2 in BOTTOM 20% of D0 range")
    rest = compute_metrics(consol_rest, "D2 ABOVE 20% of D0 range")
    all_c = compute_metrics(consol, "ALL consolidation (no D2 filter)")

    # Finer D2 close buckets
    d2_bins = [-999, 0, 0.10, 0.20, 0.40, 0.60, 1.0]
    d2_labels = ["<0%", "0-10%", "10-20%", "20-40%", "40-60%", "60-100%"]
    consol["d2_bin"] = pd.cut(consol["d2_in_d0_range_pct"], bins=d2_bins, labels=d2_labels)

    consol["min_low_d0d2"] = consol[["day0_low", "day1_low", "day2_low"]].min(axis=1)
    consol["d3_breaks"] = consol["day3_low"] < consol["min_low_d0d2"]
    consol["d3_bear"] = consol["day3_close"] < consol["day3_open"]
    consol["d3_brk_bear"] = consol["d3_breaks"] & consol["d3_bear"]
    consol["d3_brk_hold"] = consol["d3_breaks"] & (consol["day3_close"] < consol["min_low_d0d2"])
    consol["d3_oc"] = (consol["day3_close"] - consol["day3_open"]) / consol["day3_open"] * 100

    print(f"\n  --- D3 breakdown by D2 close position in D0 range ---")
    print(f"  {'D2 Close Bin':<12} {'N':>7} {'D3 Brk%':>8} {'D3 B+Bear':>10} {'D3 B+Hold':>10} {'D3 OC%':>8} {'Bear%':>7}")
    print(f"  {'-'*70}")
    for label in d2_labels:
        g = consol[consol["d2_bin"] == label]
        if len(g) < 10:
            continue
        print(f"  {label:<12} {len(g):>7,} {g['d3_breaks'].mean()*100:>7.1f}% "
              f"{g['d3_brk_bear'].mean()*100:>9.1f}% {g['d3_brk_hold'].mean()*100:>9.1f}% "
              f"{g['d3_oc'].mean():>+7.3f}% {(g['d3_oc']<0).mean()*100:>6.1f}%")

    return consol, consol_bot20, consol_rest


if __name__ == "__main__":
    b_all, b_top20, b_rest = analyze_bullish()
    s_all, s_bot20, s_rest = analyze_bearish()
    print("\nDone.")
